"""Tests for audioquant.models — dataclasses, properties, and MODELS registry."""

from pathlib import Path

import pytest

from audioquant.models import (
    MODELS,
    AudioFile,
    BenchmarkResult,
    CodecResult,
    CompressedAudio,
    ModelInfo,
    StreamConfig,
    get_model_for_use,
)


# ---------------------------------------------------------------------------
# ModelInfo
# ---------------------------------------------------------------------------

class TestModelInfo:
    def test_total_tokens_per_second(self):
        mi = ModelInfo(
            name="test", hub_id="x", sample_rate=24000, bitrate_kbps=1.0,
            num_rvq_levels=3, token_rates=[10, 20, 30],
            params_millions=1.0, recommended_use="speech", downsampling_factor=512,
        )
        assert mi.total_tokens_per_second == 60

    def test_total_tokens_per_second_single_level(self):
        mi = ModelInfo(
            name="t", hub_id="x", sample_rate=24000, bitrate_kbps=1.0,
            num_rvq_levels=1, token_rates=[50],
            params_millions=1.0, recommended_use="speech", downsampling_factor=512,
        )
        assert mi.total_tokens_per_second == 50

    def test_compression_ratio_raw(self):
        mi = ModelInfo(
            name="t", hub_id="x", sample_rate=24000, bitrate_kbps=0.98,
            num_rvq_levels=3, token_rates=[12, 23, 47],
            params_millions=19.8, recommended_use="speech", downsampling_factor=512,
        )
        expected = (24000 * 16) / (0.98 * 1000)
        assert abs(mi.compression_ratio_raw - expected) < 1e-6

    def test_compression_ratio_raw_high_bitrate(self):
        mi = ModelInfo(
            name="t", hub_id="x", sample_rate=44100, bitrate_kbps=2.6,
            num_rvq_levels=4, token_rates=[14, 29, 57, 115],
            params_millions=54.5, recommended_use="music", downsampling_factor=384,
        )
        expected = (44100 * 16) / (2.6 * 1000)
        assert abs(mi.compression_ratio_raw - expected) < 1e-6


# ---------------------------------------------------------------------------
# AudioFile
# ---------------------------------------------------------------------------

class TestAudioFile:
    def _make(self, **kw):
        defaults = dict(
            path=Path("test.wav"), sample_rate=44100, channels=2,
            num_samples=44100, duration_seconds=1.0, format="wav",
            file_size_bytes=176400,
        )
        defaults.update(kw)
        return AudioFile(**defaults)

    def test_bitrate_kbps(self):
        af = self._make(file_size_bytes=100000, duration_seconds=2.0)
        expected = (100000 * 8) / (2.0 * 1000)
        assert abs(af.bitrate_kbps - expected) < 1e-6

    def test_bitrate_kbps_zero_duration(self):
        af = self._make(duration_seconds=0.0)
        assert af.bitrate_kbps == 0.0

    def test_bitrate_kbps_negative_duration(self):
        af = self._make(duration_seconds=-1.0)
        assert af.bitrate_kbps == 0.0

    def test_is_stereo_true(self):
        af = self._make(channels=2)
        assert af.is_stereo is True

    def test_is_stereo_false(self):
        af = self._make(channels=1)
        assert af.is_stereo is False

    def test_is_stereo_multichannel(self):
        af = self._make(channels=6)
        assert af.is_stereo is True


# ---------------------------------------------------------------------------
# CompressedAudio
# ---------------------------------------------------------------------------

class TestCompressedAudio:
    def test_total_tokens(self):
        ca = CompressedAudio(
            codes=[[1, 2, 3], [4, 5]], model_name="snac_24khz",
            sample_rate=24000, original_sample_rate=44100,
            num_samples=24000, channels=1, duration_seconds=1.0,
        )
        assert ca.total_tokens == 5

    def test_num_rvq_levels(self):
        ca = CompressedAudio(
            codes=[[1], [2], [3]], model_name="snac_24khz",
            sample_rate=24000, original_sample_rate=44100,
            num_samples=24000, channels=1, duration_seconds=1.0,
        )
        assert ca.num_rvq_levels == 3

    def test_total_tokens_empty(self):
        ca = CompressedAudio(
            codes=[], model_name="snac_24khz",
            sample_rate=24000, original_sample_rate=44100,
            num_samples=0, channels=1, duration_seconds=0.0,
        )
        assert ca.total_tokens == 0
        assert ca.num_rvq_levels == 0


# ---------------------------------------------------------------------------
# CodecResult
# ---------------------------------------------------------------------------

class TestCodecResult:
    def _make_audio_file(self, duration=1.0):
        return AudioFile(
            path=Path("test.wav"), sample_rate=44100, channels=2,
            num_samples=44100, duration_seconds=duration, format="wav",
            file_size_bytes=176400,
        )

    def test_compression_ratio_compress(self):
        cr = CodecResult(
            input_file=self._make_audio_file(), output_path=Path("out.snac"),
            operation="compress", model_name="snac_24khz",
            elapsed_seconds=0.5, input_size_bytes=100000,
            output_size_bytes=5000, device="cpu",
        )
        assert abs(cr.compression_ratio - 20.0) < 1e-6

    def test_compression_ratio_decompress(self):
        cr = CodecResult(
            input_file=self._make_audio_file(), output_path=Path("out.wav"),
            operation="decompress", model_name="snac_24khz",
            elapsed_seconds=0.5, input_size_bytes=5000,
            output_size_bytes=100000, device="cpu",
        )
        assert abs(cr.compression_ratio - 20.0) < 1e-6

    def test_compression_ratio_compress_zero_output(self):
        cr = CodecResult(
            input_file=self._make_audio_file(), output_path=Path("out.snac"),
            operation="compress", model_name="snac_24khz",
            elapsed_seconds=0.5, input_size_bytes=100000,
            output_size_bytes=0, device="cpu",
        )
        assert cr.compression_ratio == 0.0

    def test_compression_ratio_decompress_zero_input(self):
        cr = CodecResult(
            input_file=self._make_audio_file(), output_path=Path("out.wav"),
            operation="decompress", model_name="snac_24khz",
            elapsed_seconds=0.5, input_size_bytes=0,
            output_size_bytes=100000, device="cpu",
        )
        assert cr.compression_ratio == 0.0

    def test_speed_realtime(self):
        cr = CodecResult(
            input_file=self._make_audio_file(duration=10.0),
            output_path=Path("out.snac"), operation="compress",
            model_name="snac_24khz", elapsed_seconds=2.0,
            input_size_bytes=100000, output_size_bytes=5000, device="cpu",
        )
        assert abs(cr.speed_realtime - 5.0) < 1e-6

    def test_speed_realtime_zero_elapsed(self):
        cr = CodecResult(
            input_file=self._make_audio_file(duration=10.0),
            output_path=Path("out.snac"), operation="compress",
            model_name="snac_24khz", elapsed_seconds=0.0,
            input_size_bytes=100000, output_size_bytes=5000, device="cpu",
        )
        assert cr.speed_realtime == 0.0


# ---------------------------------------------------------------------------
# BenchmarkResult
# ---------------------------------------------------------------------------

class TestBenchmarkResult:
    def test_defaults(self):
        af = AudioFile(
            path=Path("test.wav"), sample_rate=44100, channels=1,
            num_samples=44100, duration_seconds=1.0, format="wav",
        )
        br = BenchmarkResult(
            model_name="snac_24khz", audio_file=af,
            encode_time=0.5, decode_time=0.6,
            compressed_size_bytes=5000, compression_ratio=20.0,
        )
        assert br.snr_db is None
        assert br.pesq_score is None
        assert br.spectral_distance is None
        assert br.device == "cpu"


# ---------------------------------------------------------------------------
# StreamConfig
# ---------------------------------------------------------------------------

class TestStreamConfig:
    def test_defaults(self):
        sc = StreamConfig()
        assert sc.model_name == "snac_24khz"
        assert sc.chunk_duration_seconds == 1.0
        assert sc.overlap_seconds == 0.05
        assert sc.device == "cpu"
        assert sc.buffer_size == 4096

    def test_custom(self):
        sc = StreamConfig(
            model_name="snac_44khz", chunk_duration_seconds=2.0,
            overlap_seconds=0.1, device="cuda", buffer_size=8192,
        )
        assert sc.model_name == "snac_44khz"
        assert sc.buffer_size == 8192


# ---------------------------------------------------------------------------
# MODELS registry
# ---------------------------------------------------------------------------

class TestModelsRegistry:
    def test_has_three_entries(self):
        assert len(MODELS) == 3

    def test_keys(self):
        assert set(MODELS.keys()) == {"snac_24khz", "snac_32khz", "snac_44khz"}

    def test_snac_24khz_fields(self):
        m = MODELS["snac_24khz"]
        assert m.sample_rate == 24000
        assert m.bitrate_kbps == 0.98
        assert m.num_rvq_levels == 3
        assert m.token_rates == [12, 23, 47]
        assert m.params_millions == 19.8
        assert m.recommended_use == "speech"

    def test_snac_32khz_fields(self):
        m = MODELS["snac_32khz"]
        assert m.sample_rate == 32000
        assert m.num_rvq_levels == 4
        assert m.recommended_use == "music"

    def test_snac_44khz_fields(self):
        m = MODELS["snac_44khz"]
        assert m.sample_rate == 44100
        assert m.bitrate_kbps == 2.6
        assert m.num_rvq_levels == 4
        assert m.recommended_use == "music"


# ---------------------------------------------------------------------------
# get_model_for_use
# ---------------------------------------------------------------------------

class TestGetModelForUse:
    def test_speech(self):
        m = get_model_for_use("speech")
        assert m.name == "snac_24khz"

    def test_music(self):
        m = get_model_for_use("music")
        # First match — snac_32khz
        assert m.recommended_use == "music"

    def test_invalid_use(self):
        with pytest.raises(ValueError, match="Unknown use case"):
            get_model_for_use("video")
