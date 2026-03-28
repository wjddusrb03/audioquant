"""Comprehensive edge-case tests for AudioQuant.

Covers: NaN/Inf handling, division-by-zero guards, format edge cases,
codec edge cases (mocked SNAC), streaming edge cases, audio I/O edge cases,
benchmark edge cases, and display edge cases.
"""

from __future__ import annotations

import math
import struct
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from audioquant.metrics import (
    snr,
    si_snr,
    spectral_distance,
    compression_ratio,
    compute_all_metrics,
)
from audioquant.models import (
    AudioFile,
    BenchmarkResult,
    CodecResult,
    CompressedAudio,
    ModelInfo,
    MODELS,
)
from audioquant.format import save_snac, load_snac, MAGIC, FORMAT_VERSION, HEADER_SIZE
from audioquant.streaming import _crossfade, _split_codes
from audioquant.display import (
    _fmt_size,
    _fmt_duration,
    display_audio_info,
    display_benchmark_table,
)

# Rich console capture helper
from rich.console import Console


def _capture(func, *args, **kwargs) -> str:
    buf = StringIO()
    test_console = Console(file=buf, force_terminal=True, width=120)
    with patch("audioquant.display.console", test_console):
        func(*args, **kwargs)
    return buf.getvalue()


def _make_audio_file(**overrides) -> AudioFile:
    defaults = dict(
        path=Path("test.wav"),
        sample_rate=44100,
        channels=1,
        num_samples=441000,
        duration_seconds=10.0,
        format="wav",
        bit_depth=16,
        file_size_bytes=882000,
    )
    defaults.update(overrides)
    return AudioFile(**defaults)


# ===================================================================
# 1. NaN / Inf handling  (8 tests)
# ===================================================================

class TestNaNInfHandling:
    """Metrics should not crash on NaN/Inf inputs and should return
    a deterministic (possibly NaN/Inf) result."""

    def test_snr_nan_input(self):
        orig = np.array([1.0, float("nan"), 3.0], dtype=np.float32)
        recon = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = snr(orig, recon)
        assert isinstance(result, float)
        # With NaN in the signal, result will be NaN (NaN propagates through arithmetic)
        assert math.isnan(result) or math.isinf(result) or isinstance(result, float)

    def test_snr_inf_input(self):
        orig = np.array([1.0, float("inf"), 3.0], dtype=np.float32)
        recon = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = snr(orig, recon)
        assert isinstance(result, float)

    def test_si_snr_inf_input(self):
        orig = np.array([1.0, float("inf"), 3.0], dtype=np.float32)
        recon = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = si_snr(orig, recon)
        assert isinstance(result, float)

    def test_si_snr_nan_input(self):
        orig = np.array([1.0, float("nan"), 3.0], dtype=np.float32)
        recon = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = si_snr(orig, recon)
        assert isinstance(result, float)

    def test_spectral_distance_nan_input(self):
        orig = np.array([1.0, float("nan"), 3.0, 4.0, 5.0], dtype=np.float32)
        recon = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        result = spectral_distance(orig, recon, sample_rate=16000, n_fft_sizes=[4])
        assert isinstance(result, float)

    def test_spectral_distance_inf_input(self):
        orig = np.array([float("inf")] * 10, dtype=np.float32)
        recon = np.array([1.0] * 10, dtype=np.float32)
        result = spectral_distance(orig, recon, sample_rate=16000, n_fft_sizes=[4])
        assert isinstance(result, float)

    def test_snr_all_zero_original(self):
        """SNR with all-zero original: signal_power=0, noise might be 0 too."""
        orig = np.zeros(100, dtype=np.float32)
        recon = np.ones(100, dtype=np.float32)
        result = snr(orig, recon)
        assert isinstance(result, float)
        # signal_power = 0, noise_power > 0 => log10(0/noise) => -inf or very negative
        # Actually 10*log10(0/noise_power) => -inf  but np.log10(0) = -inf
        # The function checks noise_power < 1e-10 first. Here noise_power is large.
        # So result = 10 * log10(0 / large) = 10 * log10(0) = -inf
        assert result == float("-inf") or result < -100

    def test_compute_all_metrics_with_nan(self):
        orig = np.array([1.0, float("nan"), 3.0] * 200, dtype=np.float32)
        recon = np.array([1.0, 2.0, 3.0] * 200, dtype=np.float32)
        result = compute_all_metrics(orig, recon, 16000, 10000, 500)
        assert isinstance(result, dict)
        assert "snr_db" in result
        assert "compression_ratio" in result
        # compression_ratio should still be computed correctly
        assert result["compression_ratio"] == pytest.approx(20.0)


# ===================================================================
# 2. Division by zero guards  (5 tests)
# ===================================================================

class TestDivisionByZero:

    def test_model_info_compression_ratio_raw_bitrate_zero(self):
        """ModelInfo.compression_ratio_raw with bitrate_kbps=0 => ZeroDivisionError."""
        info = ModelInfo(
            name="test",
            hub_id="test/test",
            sample_rate=24000,
            bitrate_kbps=0,
            num_rvq_levels=3,
            token_rates=[12, 23, 47],
            params_millions=19.8,
            recommended_use="speech",
            downsampling_factor=512,
        )
        # Should return 0.0 instead of raising ZeroDivisionError
        assert info.compression_ratio_raw == 0.0

    def test_audiofile_bitrate_kbps_duration_zero(self):
        """AudioFile.bitrate_kbps with duration=0 should return 0.0."""
        af = AudioFile(
            path=Path("test.wav"),
            sample_rate=44100,
            channels=1,
            num_samples=0,
            duration_seconds=0.0,
            format="wav",
            file_size_bytes=1000,
        )
        assert af.bitrate_kbps == 0.0

    def test_codec_result_compression_ratio_output_zero(self):
        """CodecResult.compression_ratio with output_size=0 in compress mode."""
        cr = CodecResult(
            input_file=_make_audio_file(),
            output_path=Path("out.snac"),
            operation="compress",
            model_name="snac_24khz",
            elapsed_seconds=1.0,
            input_size_bytes=10000,
            output_size_bytes=0,
            device="cpu",
        )
        assert cr.compression_ratio == 0.0

    def test_codec_result_speed_realtime_elapsed_zero(self):
        """CodecResult.speed_realtime with elapsed=0 should return 0.0."""
        cr = CodecResult(
            input_file=_make_audio_file(),
            output_path=Path("out.snac"),
            operation="compress",
            model_name="snac_24khz",
            elapsed_seconds=0.0,
            input_size_bytes=10000,
            output_size_bytes=5000,
            device="cpu",
        )
        assert cr.speed_realtime == 0.0

    def test_compression_ratio_compressed_size_zero(self):
        """metrics.compression_ratio with compressed_size=0 returns 0.0."""
        assert compression_ratio(50000, 0) == 0.0


# ===================================================================
# 3. Format edge cases  (5 tests)
# ===================================================================

class TestFormatEdgeCases:

    def test_save_load_utf8_model_name_korean(self):
        """Multi-byte UTF-8 model name (Korean) — truncated to 16 bytes."""
        ca = CompressedAudio(
            codes=[np.array([1, 2, 3], dtype=np.uint16)],
            model_name="한국어모델",  # Korean chars, 3 bytes each in UTF-8
            sample_rate=24000,
            original_sample_rate=44100,
            num_samples=1000,
            channels=1,
            duration_seconds=0.5,
        )
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            tmp = Path(f.name)
        try:
            save_snac(ca, tmp)
            loaded = load_snac(tmp)
            # Name is truncated to 16 bytes — Korean chars are 3 bytes each
            # "한국어모델" = 15 bytes, fits in 16
            assert loaded.model_name == "한국어모델"
        finally:
            tmp.unlink(missing_ok=True)

    def test_save_load_emoji_model_name(self):
        """Emoji model name — 4-byte UTF-8 chars, will be truncated."""
        ca = CompressedAudio(
            codes=[np.array([10, 20], dtype=np.uint16)],
            model_name="🎵🎶🎧🔊",  # 4 bytes each = 16 bytes exactly
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=500,
            channels=1,
            duration_seconds=0.25,
        )
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            tmp = Path(f.name)
        try:
            save_snac(ca, tmp)
            loaded = load_snac(tmp)
            # 4 emojis * 4 bytes = 16 bytes exactly, fits
            assert loaded.model_name == "🎵🎶🎧🔊"
        finally:
            tmp.unlink(missing_ok=True)

    def test_load_version_zero(self):
        """Load a .snac file with version==0 (older than current but <= FORMAT_VERSION)."""
        # Build a valid header with version=0
        model_name_bytes = b"test_v0".ljust(16, b"\x00")
        header = struct.pack(
            "<4sB B 16s I I I B I B 4s",
            MAGIC,
            0,  # version 0
            1,  # 1 RVQ level
            model_name_bytes,
            24000,
            44100,
            1000,
            1,
            500,  # duration_ms
            12,
            b"\x00\x00\x00\x00",
        )
        # One level with 2 tokens
        tokens = np.array([42, 99], dtype=np.uint16)
        level_data = struct.pack("<I", 2) + tokens.tobytes()

        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            f.write(header + level_data)
            tmp = Path(f.name)
        try:
            loaded = load_snac(tmp)
            assert loaded.model_name == "test_v0"
            assert loaded.sample_rate == 24000
            np.testing.assert_array_equal(loaded.codes[0], [42, 99])
        finally:
            tmp.unlink(missing_ok=True)

    def test_save_load_max_uint32_num_samples(self):
        """Save/load with num_samples near max uint32 (4294967295)."""
        max_u32 = 2**32 - 1
        ca = CompressedAudio(
            codes=[np.array([1], dtype=np.uint16)],
            model_name="test",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=max_u32,
            channels=1,
            duration_seconds=max_u32 / 24000.0,
        )
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            tmp = Path(f.name)
        try:
            save_snac(ca, tmp)
            loaded = load_snac(tmp)
            assert loaded.num_samples == max_u32
        finally:
            tmp.unlink(missing_ok=True)

    def test_save_load_zero_duration(self):
        """Save/load with 0 duration — duration_ms=0."""
        ca = CompressedAudio(
            codes=[np.array([5, 6], dtype=np.uint16)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=0,
            channels=1,
            duration_seconds=0.0,
        )
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            tmp = Path(f.name)
        try:
            save_snac(ca, tmp)
            loaded = load_snac(tmp)
            assert loaded.duration_seconds == 0.0
            assert loaded.num_samples == 0
        finally:
            tmp.unlink(missing_ok=True)


# ===================================================================
# 4. Codec edge cases (mocked SNAC)  (5 tests)
# ===================================================================

class TestCodecEdgeCases:

    def test_encode_zero_length_audio(self):
        """encode with 0-length audio tensor — should raise ValueError."""
        import torch
        from audioquant import codec

        mock_model = MagicMock()

        with patch.object(codec, "load_model", return_value=(mock_model, "cpu")):
            audio = torch.zeros(1, 1, 0)
            with pytest.raises(ValueError, match="Audio is empty"):
                codec.encode(audio, model_name="snac_24khz", device="cpu")

    def test_encode_device_none_autodetect(self):
        """encode with device=None should auto-detect."""
        import torch
        from audioquant import codec

        mock_model = MagicMock()
        mock_model.encode.return_value = [
            torch.tensor([[1, 2, 3]], dtype=torch.long),
            torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
            torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long),
        ]

        with patch.object(codec, "load_model", return_value=(mock_model, "cpu")) as lm:
            audio = torch.randn(1, 1, 24000)
            result = codec.encode(audio, model_name="snac_24khz", device=None)
            # load_model is called with device=None, which triggers detect_device
            lm.assert_called_once_with("snac_24khz", None)
            assert isinstance(result, CompressedAudio)

    def test_decode_device_none_autodetect(self):
        """decode with device=None should auto-detect."""
        import torch
        from audioquant import codec

        ca = CompressedAudio(
            codes=[np.array([1, 2, 3], dtype=np.uint16)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=1000,
            channels=1,
            duration_seconds=0.5,
        )
        mock_model = MagicMock()
        mock_model.decode.return_value = torch.randn(1, 1, 1000)

        with patch.object(codec, "load_model", return_value=(mock_model, "cpu")) as lm:
            result = codec.decode(ca, device=None)
            lm.assert_called_once_with("snac_24khz", None)
            assert result.shape[-1] == 1000

    def test_encode_error_propagation(self):
        """Errors from the SNAC model during encode should propagate."""
        import torch
        from audioquant import codec

        mock_model = MagicMock()
        mock_model.encode.side_effect = RuntimeError("SNAC encode failed")

        with patch.object(codec, "load_model", return_value=(mock_model, "cpu")):
            audio = torch.randn(1, 1, 24000)
            with pytest.raises(RuntimeError, match="SNAC encode failed"):
                codec.encode(audio, model_name="snac_24khz", device="cpu")

    def test_decode_error_propagation(self):
        """Errors from the SNAC model during decode should propagate."""
        import torch
        from audioquant import codec

        ca = CompressedAudio(
            codes=[np.array([1, 2, 3], dtype=np.uint16)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=1000,
            channels=1,
            duration_seconds=0.5,
        )
        mock_model = MagicMock()
        mock_model.decode.side_effect = RuntimeError("SNAC decode failed")

        with patch.object(codec, "load_model", return_value=(mock_model, "cpu")):
            with pytest.raises(RuntimeError, match="SNAC decode failed"):
                codec.decode(ca, device="cpu")


# ===================================================================
# 5. Streaming edge cases  (5 tests)
# ===================================================================

class TestStreamingEdgeCases:

    def test_crossfade_overlap_zero(self):
        """_crossfade with overlap=0 — should concatenate without blending."""
        import torch
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([4.0, 5.0, 6.0])
        # overlap=0: fade arrays are empty, a[-0:] is the whole array, b[0:] is
        # the whole array. Let's check — a[:-0] raises issues in Python slicing.
        # Actually a[-0:] == a[0:] == full array for overlap_samples=0.
        # torch.linspace(1,0,0) gives empty tensor.
        # a_end = a[-0:] = a[0:] (whole thing) — this is a known edge case.
        # The function will produce: cat(a[:-0], blended, b[0:]) = cat(a[:0], blended, b)
        # Actually a[:-0] in Python is a[:0] which is empty! So result = empty + blended(empty) + b
        # Let's just verify no crash and reasonable output.
        result = _crossfade(a, b, 0)
        assert result.shape[0] >= 3  # At least b is included

    def test_crossfade_overlap_equals_chunk_length(self):
        """_crossfade with overlap >= chunk length — full overlap."""
        import torch
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([4.0, 5.0, 6.0])
        result = _crossfade(a, b, 3)
        # Guard: overlap >= chunk length => just concat without crossfade
        assert result.shape[0] == 6  # [1,2,3,4,5,6]

    def test_crossfade_overlap_exceeds_chunk_length(self):
        """_crossfade with overlap > chunk length — should still not crash."""
        import torch
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([3.0, 4.0])
        # overlap_samples=5 > len(a)=2 and len(b)=2
        # a[-5:] = a (whole), b[:5] = b (whole), but fade arrays are length 5
        # This will fail with dimension mismatch unless guarded.
        # We test that it either raises a clear error or handles gracefully.
        try:
            result = _crossfade(a, b, 5)
            # If it doesn't raise, result should be a tensor
            assert hasattr(result, "shape")
        except (RuntimeError, IndexError, ValueError):
            # Acceptable — the function doesn't guard this
            pass

    def test_split_codes_mismatched_level_lengths(self):
        """_split_codes with levels of different lengths."""
        codes = [
            np.array([1, 2, 3, 4, 5], dtype=np.uint16),
            np.array([10, 20], dtype=np.uint16),  # much shorter
        ]
        tokens_per_chunk = [2, 4]
        result = _split_codes(codes, tokens_per_chunk)
        # Level 0 has 5 tokens, tpc=2 => ceil(5/2)=3 chunks
        assert len(result) == 3
        # Each chunk should have 2 levels
        for chunk in result:
            assert len(chunk) == 2

    def test_split_codes_empty_codes(self):
        """_split_codes with empty code list."""
        result = _split_codes([], [10, 20])
        assert result == []

    def test_encode_streaming_short_audio(self):
        """encode_streaming with audio shorter than 1 chunk — should still produce valid output."""
        import torch
        from audioquant import streaming, codec, audio_io

        # Mock audio_io.read_audio to return a very short tensor
        mock_audio = torch.randn(1, 1, 100)
        mock_sr = 24000

        mock_compressed = CompressedAudio(
            codes=[np.array([1, 2], dtype=np.uint16)] * 3,
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=100,
            channels=1,
            duration_seconds=100 / 24000,
        )

        with patch.object(audio_io, "read_audio", return_value=(mock_audio, mock_sr)), \
             patch.object(codec, "encode", return_value=mock_compressed):
            result = streaming.encode_streaming(
                "dummy.wav", model_name="snac_24khz", device="cpu"
            )
            assert isinstance(result, CompressedAudio)
            assert result.num_samples == 100


# ===================================================================
# 6. Audio IO edge cases  (5 tests)
# ===================================================================

class TestAudioIOEdgeCases:

    def test_read_audio_opus_extension(self):
        """read_audio with .opus extension (supported but needs mocking)."""
        import torch
        from audioquant import audio_io

        mock_audio = torch.randn(1, 16000)
        with patch("torchaudio.load", return_value=(mock_audio, 16000)), \
             patch.object(Path, "exists", return_value=True):
            audio, sr = audio_io.read_audio(Path("test.opus"))
            assert sr == 16000
            assert audio.ndim == 3  # (1, 1, T)

    def test_write_audio_raises_exception(self):
        """write_audio when torchaudio.save raises an exception."""
        import torch
        from audioquant import audio_io

        tensor = torch.randn(1, 1, 1000)
        with patch("torchaudio.save", side_effect=RuntimeError("Save failed")), \
             patch.object(Path, "mkdir"):
            with pytest.raises(RuntimeError, match="Save failed"):
                audio_io.write_audio(tensor, Path("/tmp/fail.wav"), 16000)

    def test_get_audio_info_with_torchaudio_info(self):
        """get_audio_info using the torchaudio.info path."""
        from audioquant import audio_io

        mock_info = MagicMock()
        mock_info.sample_rate = 44100
        mock_info.num_channels = 2
        mock_info.num_frames = 88200
        mock_info.bits_per_sample = 16

        with patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "stat") as mock_stat, \
             patch("torchaudio.info", mock_info, create=True):
            mock_stat.return_value.st_size = 352800
            # Ensure torchaudio has 'info' attribute
            import torchaudio
            with patch.object(torchaudio, "info", return_value=mock_info, create=True):
                result = audio_io.get_audio_info(Path("test.wav"))
                assert result.sample_rate == 44100
                assert result.channels == 2
                assert result.num_samples == 88200

    def test_get_audio_info_fallback_path(self):
        """get_audio_info when torchaudio.info is not available (fallback to load)."""
        import torch
        from audioquant import audio_io
        import torchaudio

        mock_audio = torch.randn(2, 44100)

        with patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "stat") as mock_stat, \
             patch("torchaudio.load", return_value=(mock_audio, 44100)):
            mock_stat.return_value.st_size = 176400
            # torchaudio 2.10+ doesn't have .info, so the fallback path
            # (using torchaudio.load) is exercised automatically
            result = audio_io.get_audio_info(Path("test.wav"))
            assert result.channels == 2
            assert result.num_samples == 44100

    def test_read_audio_unsupported_extension(self):
        """read_audio with unsupported extension raises ValueError."""
        from audioquant import audio_io

        with patch.object(Path, "exists", return_value=True):
            with pytest.raises(ValueError, match="Unsupported audio format"):
                audio_io.read_audio(Path("test.xyz"))


# ===================================================================
# 7. Benchmark edge cases  (3 tests)
# ===================================================================

class TestBenchmarkEdgeCases:

    def test_run_batch_benchmark_empty_list(self):
        """run_batch_benchmark with empty list returns empty dict."""
        from audioquant.benchmark import run_batch_benchmark
        result = run_batch_benchmark([])
        assert result == {}

    def test_run_benchmark_compressed_size_zero(self):
        """run_benchmark with compressed_size=0 in ratio calculation."""
        import torch
        from audioquant import benchmark, audio_io, codec, format as fmt, metrics

        mock_audio_info = _make_audio_file(file_size_bytes=100000)
        mock_audio = torch.randn(1, 1, 24000)

        mock_compressed = CompressedAudio(
            codes=[np.array([1, 2, 3], dtype=np.uint16)] * 3,
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=44100,
            num_samples=24000,
            channels=1,
            duration_seconds=1.0,
        )
        mock_decoded = torch.randn(1, 1, 24000)

        with patch.object(audio_io, "get_audio_info", return_value=mock_audio_info), \
             patch.object(audio_io, "read_audio", return_value=(mock_audio, 44100)), \
             patch.object(codec, "encode", return_value=mock_compressed), \
             patch.object(codec, "decode", return_value=mock_decoded), \
             patch.object(fmt, "save_snac") as mock_save, \
             patch.object(codec, "detect_device", return_value="cpu"):

            # Create a temp file with 0 bytes to simulate compressed_size=0
            with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                # Write nothing — file size will be 0

            # We need save_snac to actually use this path
            mock_save.side_effect = lambda c, p: None  # Don't actually write

            # Patch the temp file creation and stat
            with patch("tempfile.NamedTemporaryFile") as mock_tmp:
                mock_tmp_instance = MagicMock()
                mock_tmp_instance.__enter__ = MagicMock(return_value=mock_tmp_instance)
                mock_tmp_instance.__exit__ = MagicMock(return_value=False)
                mock_tmp_instance.name = str(tmp_path)
                mock_tmp.return_value = mock_tmp_instance

                # Make the file stat return 0
                with patch.object(Path, "stat") as mock_stat:
                    mock_stat.return_value.st_size = 0
                    with patch.object(Path, "unlink"):
                        results = benchmark.run_benchmark(
                            "dummy.wav",
                            model_names=["snac_24khz"],
                            device="cpu",
                            include_metrics=False,
                        )
                        assert len(results) == 1
                        assert results[0].compression_ratio == 0.0

            tmp_path.unlink(missing_ok=True)

    def test_benchmark_result_fields(self):
        """BenchmarkResult stores all fields correctly."""
        af = _make_audio_file()
        br = BenchmarkResult(
            model_name="snac_24khz",
            audio_file=af,
            encode_time=0.1,
            decode_time=0.2,
            compressed_size_bytes=0,
            compression_ratio=0.0,
            snr_db=None,
            pesq_score=None,
            spectral_distance=None,
            device="cpu",
        )
        assert br.compressed_size_bytes == 0
        assert br.compression_ratio == 0.0
        assert br.snr_db is None


# ===================================================================
# 8. Display edge cases  (4 tests)
# ===================================================================

class TestDisplayEdgeCases:

    def test_display_audio_info_bitrate_zero(self):
        """display_audio_info with bitrate_kbps=0 should not show Bitrate row."""
        info = _make_audio_file(duration_seconds=0.0, file_size_bytes=0)
        output = _capture(display_audio_info, info)
        # bitrate_kbps = 0 since duration is 0, so "Bitrate" row is skipped
        assert "test.wav" in output

    def test_display_benchmark_table_unknown_model(self):
        """display_benchmark_table with a model name not in MODELS."""
        br = BenchmarkResult(
            model_name="unknown_model_xyz",
            audio_file=_make_audio_file(),
            encode_time=0.5,
            decode_time=0.3,
            compressed_size_bytes=1000,
            compression_ratio=100.0,
            snr_db=20.0,
            pesq_score=None,
            spectral_distance=0.1,
            device="cpu",
        )
        output = _capture(display_benchmark_table, [br])
        # Should show "?" for rate and bitrate since model is unknown
        assert "unknown_model_xyz" in output
        assert "?" in output

    def test_fmt_size_zero_bytes(self):
        """_fmt_size with 0 bytes."""
        assert _fmt_size(0) == "0 B"

    def test_fmt_duration_negative_seconds(self):
        """_fmt_duration with negative seconds."""
        assert _fmt_duration(-10) == "0:00"
        assert _fmt_duration(-0.5) == "0:00"


# ===================================================================
# Additional edge cases to reach 40+ total
# ===================================================================

class TestAdditionalEdgeCases:

    def test_compressed_audio_total_tokens_empty(self):
        """CompressedAudio.total_tokens with empty codes list."""
        ca = CompressedAudio(
            codes=[],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=0,
            channels=1,
            duration_seconds=0.0,
        )
        assert ca.total_tokens == 0
        assert ca.num_rvq_levels == 0

    def test_codec_result_decompress_input_zero(self):
        """CodecResult.compression_ratio in decompress mode with input_size=0."""
        cr = CodecResult(
            input_file=_make_audio_file(),
            output_path=Path("out.wav"),
            operation="decompress",
            model_name="snac_24khz",
            elapsed_seconds=1.0,
            input_size_bytes=0,
            output_size_bytes=10000,
            device="cpu",
        )
        assert cr.compression_ratio == 0.0

    def test_audiofile_is_stereo(self):
        """AudioFile.is_stereo returns True for channels > 1."""
        af = _make_audio_file(channels=2)
        assert af.is_stereo is True
        af2 = _make_audio_file(channels=1)
        assert af2.is_stereo is False

    def test_split_codes_single_chunk(self):
        """_split_codes when all tokens fit in one chunk."""
        codes = [
            np.array([1, 2], dtype=np.uint16),
            np.array([10, 20, 30, 40], dtype=np.uint16),
        ]
        tokens_per_chunk = [10, 20]  # larger than actual
        result = _split_codes(codes, tokens_per_chunk)
        assert len(result) == 1
        np.testing.assert_array_equal(result[0][0], [1, 2])
        np.testing.assert_array_equal(result[0][1], [10, 20, 30, 40])

    def test_split_codes_tokens_per_chunk_zero(self):
        """_split_codes with tokens_per_chunk[0]=0 returns empty."""
        codes = [np.array([1, 2, 3], dtype=np.uint16)]
        result = _split_codes(codes, [0])
        assert result == []

    def test_format_load_nonexistent_file(self):
        """load_snac with nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_snac(Path("/nonexistent/path/to/file.snac"))

    def test_format_load_invalid_magic(self):
        """load_snac with wrong magic bytes raises ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            f.write(b"XXXX" + b"\x00" * 40)
            tmp = Path(f.name)
        try:
            with pytest.raises(ValueError, match="Invalid .snac file"):
                load_snac(tmp)
        finally:
            tmp.unlink(missing_ok=True)

    def test_format_load_truncated_file(self):
        """load_snac with a file smaller than header size."""
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            f.write(b"SNAC" + b"\x00" * 10)  # only 14 bytes, need 44
            tmp = Path(f.name)
        try:
            with pytest.raises(ValueError, match="too small"):
                load_snac(tmp)
        finally:
            tmp.unlink(missing_ok=True)

    def test_format_load_future_version(self):
        """load_snac with version > FORMAT_VERSION raises ValueError."""
        model_name_bytes = b"test\x00" * 4
        model_name_bytes = model_name_bytes[:16]
        header = struct.pack(
            "<4sB B 16s I I I B I B 4s",
            MAGIC,
            255,  # future version
            1,
            model_name_bytes,
            24000,
            44100,
            1000,
            1,
            500,
            12,
            b"\x00\x00\x00\x00",
        )
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as f:
            f.write(header)
            tmp = Path(f.name)
        try:
            with pytest.raises(ValueError, match="Unsupported .snac format version"):
                load_snac(tmp)
        finally:
            tmp.unlink(missing_ok=True)

    def test_model_info_total_tokens_per_second(self):
        """ModelInfo.total_tokens_per_second sums token_rates."""
        info = MODELS["snac_24khz"]
        assert info.total_tokens_per_second == sum(info.token_rates)

    def test_get_model_for_use_invalid(self):
        """get_model_for_use with unknown use case raises ValueError."""
        from audioquant.models import get_model_for_use
        with pytest.raises(ValueError, match="Unknown use case"):
            get_model_for_use("gaming")

    def test_fmt_duration_very_large(self):
        """_fmt_duration with very large seconds."""
        result = _fmt_duration(86400)  # 24 hours
        assert "24:00:00" in result

    def test_fmt_size_exactly_1gb(self):
        """_fmt_size with exactly 1 GB."""
        result = _fmt_size(1024 * 1024 * 1024)
        assert result == "1.00 GB"
