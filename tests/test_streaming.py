"""Tests for audioquant.streaming module — codec and audio_io are mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, call

import numpy as np
import pytest
import torch

from audioquant.models import CompressedAudio, StreamConfig
from audioquant.streaming import _crossfade, _split_codes

# Pre-import submodules so they exist as attributes of the audioquant package for patching
import audioquant.audio_io  # noqa: E402
import audioquant.codec  # noqa: E402


# ---------------------------------------------------------------------------
# StreamConfig defaults
# ---------------------------------------------------------------------------

class TestStreamConfig:
    def test_defaults(self):
        cfg = StreamConfig()
        assert cfg.model_name == "snac_24khz"
        assert cfg.chunk_duration_seconds == 1.0
        assert cfg.overlap_seconds == 0.05
        assert cfg.device == "cpu"
        assert cfg.buffer_size == 4096

    def test_custom_values(self):
        cfg = StreamConfig(
            model_name="snac_32khz",
            chunk_duration_seconds=2.0,
            overlap_seconds=0.1,
            device="cuda",
            buffer_size=8192,
        )
        assert cfg.model_name == "snac_32khz"
        assert cfg.chunk_duration_seconds == 2.0
        assert cfg.overlap_seconds == 0.1
        assert cfg.device == "cuda"
        assert cfg.buffer_size == 8192


# ---------------------------------------------------------------------------
# _split_codes
# ---------------------------------------------------------------------------

class TestSplitCodes:
    def test_single_chunk(self):
        codes = [np.arange(10, dtype=np.uint16)]
        result = _split_codes(codes, [10])
        assert len(result) == 1
        np.testing.assert_array_equal(result[0][0], np.arange(10))

    def test_two_chunks(self):
        codes = [np.arange(20, dtype=np.uint16)]
        result = _split_codes(codes, [10])
        assert len(result) == 2
        np.testing.assert_array_equal(result[0][0], np.arange(10))
        np.testing.assert_array_equal(result[1][0], np.arange(10, 20))

    def test_uneven_last_chunk(self):
        codes = [np.arange(15, dtype=np.uint16)]
        result = _split_codes(codes, [10])
        assert len(result) == 2
        assert len(result[1][0]) == 5

    def test_three_rvq_levels(self):
        codes = [
            np.arange(12, dtype=np.uint16),
            np.arange(24, dtype=np.uint16),
            np.arange(48, dtype=np.uint16),
        ]
        result = _split_codes(codes, [6, 12, 24])
        assert len(result) == 2
        # First chunk: [0..5], [0..11], [0..23]
        assert len(result[0][0]) == 6
        assert len(result[0][1]) == 12
        assert len(result[0][2]) == 24

    def test_four_rvq_levels(self):
        codes = [
            np.arange(10, dtype=np.uint16),
            np.arange(20, dtype=np.uint16),
            np.arange(40, dtype=np.uint16),
            np.arange(80, dtype=np.uint16),
        ]
        result = _split_codes(codes, [5, 10, 20, 40])
        assert len(result) == 2
        for chunk in result:
            assert len(chunk) == 4

    def test_empty_codes(self):
        result = _split_codes([], [10])
        assert result == []

    def test_zero_tokens_per_chunk(self):
        codes = [np.arange(10, dtype=np.uint16)]
        result = _split_codes(codes, [0])
        assert result == []

    def test_large_chunk_size(self):
        codes = [np.arange(5, dtype=np.uint16)]
        result = _split_codes(codes, [100])
        assert len(result) == 1
        assert len(result[0][0]) == 5


# ---------------------------------------------------------------------------
# _crossfade
# ---------------------------------------------------------------------------

class TestCrossfade:
    def test_output_length(self):
        a = torch.ones(1000)
        b = torch.ones(1000)
        result = _crossfade(a, b, overlap_samples=100)
        expected_len = 1000 + 1000 - 100
        assert len(result) == expected_len

    def test_blending(self):
        a = torch.ones(200) * 2.0
        b = torch.ones(200) * 4.0
        overlap = 100
        result = _crossfade(a, b, overlap)

        # Middle of crossfade region should be a blend
        # At midpoint: fade_out=0.5, fade_in=0.5 -> 2*0.5 + 4*0.5 = 3.0
        mid_idx = 100 + 50  # 100 (non-overlap from a) + 50 (midpoint of overlap)
        assert result[mid_idx].item() == pytest.approx(3.0, abs=0.1)

    def test_non_overlap_regions_preserved(self):
        a = torch.ones(200) * 2.0
        b = torch.ones(200) * 4.0
        overlap = 50
        result = _crossfade(a, b, overlap)

        # First part of a (before overlap) should be 2.0
        assert torch.allclose(result[:150], torch.ones(150) * 2.0)
        # Last part of b (after overlap) should be 4.0
        assert torch.allclose(result[-150:], torch.ones(150) * 4.0)

    def test_small_overlap(self):
        a = torch.ones(100)
        b = torch.ones(100)
        result = _crossfade(a, b, overlap_samples=1)
        assert len(result) == 199


# ---------------------------------------------------------------------------
# encode_streaming
# ---------------------------------------------------------------------------

class TestEncodeStreaming:
    @patch("audioquant.codec")
    @patch("audioquant.audio_io")
    def test_basic_encode(self, mock_audio_io, mock_codec):
        from audioquant.streaming import encode_streaming

        # read_audio returns (1, 1, T), original_sr
        mock_audio_io.read_audio.return_value = (
            torch.randn(1, 1, 24000),
            44100,
        )
        # codec.encode returns a CompressedAudio
        mock_codec.encode.return_value = CompressedAudio(
            codes=[np.arange(12, dtype=np.uint16), np.arange(23, dtype=np.uint16), np.arange(47, dtype=np.uint16)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=44100,
            num_samples=24000,
            channels=1,
            duration_seconds=1.0,
        )

        result = encode_streaming("test.wav", model_name="snac_24khz", device="cpu")
        assert isinstance(result, CompressedAudio)
        assert result.model_name == "snac_24khz"
        assert result.original_sample_rate == 44100
        mock_codec.encode.assert_called()

    @patch("audioquant.codec")
    @patch("audioquant.audio_io")
    def test_progress_callback_called(self, mock_audio_io, mock_codec):
        from audioquant.streaming import encode_streaming

        mock_audio_io.read_audio.return_value = (torch.randn(1, 1, 24000), 24000)
        mock_codec.encode.return_value = CompressedAudio(
            codes=[np.arange(12, dtype=np.uint16)] * 3,
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=24000,
            channels=1,
            duration_seconds=1.0,
        )

        progress_values = []
        encode_streaming(
            "test.wav",
            model_name="snac_24khz",
            device="cpu",
            progress_callback=lambda p: progress_values.append(p),
        )
        assert len(progress_values) > 0
        assert progress_values[-1] == pytest.approx(1.0)

    @patch("audioquant.codec")
    @patch("audioquant.audio_io")
    def test_multiple_chunks_concatenated(self, mock_audio_io, mock_codec):
        from audioquant.streaming import encode_streaming

        # Audio longer than one chunk (2 seconds at 24khz = 48000 samples)
        mock_audio_io.read_audio.return_value = (torch.randn(1, 1, 48000), 24000)

        def make_compressed(*args, **kwargs):
            return CompressedAudio(
                codes=[np.arange(12, dtype=np.uint16), np.arange(23, dtype=np.uint16), np.arange(47, dtype=np.uint16)],
                model_name="snac_24khz",
                sample_rate=24000,
                original_sample_rate=24000,
                num_samples=24000,
                channels=1,
                duration_seconds=1.0,
            )

        mock_codec.encode.side_effect = make_compressed

        result = encode_streaming("test.wav", model_name="snac_24khz", device="cpu")
        # Chunk size is aligned to downsampling_factor (512), so 24000 -> 23552
        # 48000 / 23552 = ~2.04, ceil = 3 chunks
        assert mock_codec.encode.call_count == 3
        # Merged codes should be longer than single chunk
        assert len(result.codes[0]) == 36  # 12 * 3

    @patch("audioquant.codec")
    @patch("audioquant.audio_io")
    def test_custom_config(self, mock_audio_io, mock_codec):
        from audioquant.streaming import encode_streaming

        mock_audio_io.read_audio.return_value = (torch.randn(1, 1, 24000), 24000)
        mock_codec.encode.return_value = CompressedAudio(
            codes=[np.arange(5, dtype=np.uint16)] * 3,
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=24000,
            channels=1,
            duration_seconds=1.0,
        )

        config = StreamConfig(model_name="snac_24khz", chunk_duration_seconds=0.5)
        result = encode_streaming("test.wav", model_name="snac_24khz", config=config, device="cpu")
        assert isinstance(result, CompressedAudio)


# ---------------------------------------------------------------------------
# decode_streaming
# ---------------------------------------------------------------------------

class TestDecodeStreaming:
    @patch("audioquant.audio_io")
    @patch("audioquant.codec")
    def test_basic_decode(self, mock_codec, mock_audio_io):
        from audioquant.streaming import decode_streaming

        mock_codec.decode.return_value = torch.randn(1, 1, 24000)
        mock_audio_io.write_audio.return_value = Path("output.wav")

        compressed = CompressedAudio(
            codes=[np.arange(12, dtype=np.uint16), np.arange(23, dtype=np.uint16), np.arange(47, dtype=np.uint16)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=24000,
            channels=1,
            duration_seconds=1.0,
        )

        result = decode_streaming(compressed, "output.wav", device="cpu")
        assert result == Path("output.wav")
        mock_codec.decode.assert_called()
        mock_audio_io.write_audio.assert_called_once()

    @patch("audioquant.audio_io")
    @patch("audioquant.codec")
    def test_decode_progress_callback(self, mock_codec, mock_audio_io):
        from audioquant.streaming import decode_streaming

        mock_codec.decode.return_value = torch.randn(1, 1, 24000)
        mock_audio_io.write_audio.return_value = Path("output.wav")

        compressed = CompressedAudio(
            codes=[np.arange(12, dtype=np.uint16), np.arange(23, dtype=np.uint16), np.arange(47, dtype=np.uint16)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=24000,
            channels=1,
            duration_seconds=1.0,
        )

        progress_values = []
        decode_streaming(
            compressed,
            "output.wav",
            device="cpu",
            progress_callback=lambda p: progress_values.append(p),
        )
        assert len(progress_values) > 0
        assert progress_values[-1] == pytest.approx(1.0)

    @patch("audioquant.audio_io")
    @patch("audioquant.codec")
    def test_decode_empty_codes(self, mock_codec, mock_audio_io):
        from audioquant.streaming import decode_streaming

        mock_audio_io.write_audio.return_value = Path("output.wav")

        compressed = CompressedAudio(
            codes=[],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=0,
            channels=1,
            duration_seconds=0.0,
        )

        result = decode_streaming(compressed, "output.wav", device="cpu")
        assert result == Path("output.wav")
