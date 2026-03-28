"""Tests for the audioquant benchmark module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, call

import numpy as np
import pytest

from audioquant.models import AudioFile, BenchmarkResult, CompressedAudio, MODELS


# ---------------------------------------------------------------------------
# Patch targets — benchmark.py uses `from . import audio_io, codec, format as fmt, metrics`
# which resolves to the actual package-level modules.
# ---------------------------------------------------------------------------
P_AUDIO_IO = "audioquant.audio_io"
P_CODEC = "audioquant.codec"
P_FMT = "audioquant.format"
P_METRICS = "audioquant.metrics"

# Pre-import the modules so they exist in sys.modules for patching
import audioquant.audio_io  # noqa: E402
import audioquant.codec  # noqa: E402
import audioquant.format  # noqa: E402
import audioquant.metrics  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_audio_file(name: str = "test.wav", duration: float = 5.0) -> AudioFile:
    return AudioFile(
        path=Path(name),
        sample_rate=44100,
        channels=1,
        num_samples=int(44100 * duration),
        duration_seconds=duration,
        format="wav",
        bit_depth=16,
        file_size_bytes=int(44100 * duration * 2),
    )


def _make_compressed_audio(model: str = "snac_24khz") -> CompressedAudio:
    return CompressedAudio(
        codes=[np.zeros(100, dtype=np.uint16) for _ in range(3)],
        model_name=model,
        sample_rate=24000,
        original_sample_rate=44100,
        num_samples=120000,
        channels=1,
        duration_seconds=5.0,
    )


def _setup_mocks(m_aio, m_codec, m_fmt, m_metrics):
    """Configure standard mock return values for benchmark dependencies."""
    audio_info = _make_audio_file()
    compressed = _make_compressed_audio()
    audio_tensor = MagicMock()
    reconstructed = MagicMock()

    m_aio.get_audio_info.return_value = audio_info
    m_aio.read_audio.return_value = (audio_tensor, 44100)
    m_codec.encode.return_value = compressed
    m_codec.decode.return_value = reconstructed
    m_codec.detect_device.return_value = "cpu"
    m_metrics.snr.return_value = 25.0
    m_metrics.spectral_distance.return_value = 0.12
    m_metrics.pesq_score.return_value = 3.5

    def fake_save(comp, path):
        path.write_bytes(b"\x00" * 1200)
        return path
    m_fmt.save_snac.side_effect = fake_save

    return audio_info, compressed, audio_tensor, reconstructed


# ===================================================================
# run_benchmark
# ===================================================================

class TestRunBenchmark:
    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_single_model(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark("test.wav", model_names=["snac_24khz"])

        assert len(results) == 1
        assert isinstance(results[0], BenchmarkResult)
        assert results[0].model_name == "snac_24khz"

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_all_models(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark("test.wav", model_names=None)

        assert len(results) == len(MODELS)
        model_names = {r.model_name for r in results}
        assert model_names == set(MODELS.keys())

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_include_metrics_true(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark(
            "test.wav",
            model_names=["snac_24khz"],
            include_metrics=True,
        )

        assert results[0].snr_db == 25.0
        assert results[0].pesq_score == 3.5
        assert results[0].spectral_distance == 0.12
        m_metrics.snr.assert_called_once()
        m_metrics.spectral_distance.assert_called_once()
        m_metrics.pesq_score.assert_called_once()

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_include_metrics_false(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark(
            "test.wav",
            model_names=["snac_24khz"],
            include_metrics=False,
        )

        assert results[0].snr_db is None
        assert results[0].pesq_score is None
        assert results[0].spectral_distance is None
        m_metrics.snr.assert_not_called()
        m_metrics.spectral_distance.assert_not_called()
        m_metrics.pesq_score.assert_not_called()

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_returns_correct_fields(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark("test.wav", model_names=["snac_24khz"])
        r = results[0]

        assert hasattr(r, "model_name")
        assert hasattr(r, "audio_file")
        assert hasattr(r, "encode_time")
        assert hasattr(r, "decode_time")
        assert hasattr(r, "compressed_size_bytes")
        assert hasattr(r, "compression_ratio")
        assert hasattr(r, "device")
        assert r.encode_time >= 0
        assert r.decode_time >= 0
        assert r.compressed_size_bytes > 0

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_encode_called_for_each_model(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        models = ["snac_24khz", "snac_32khz"]
        run_benchmark("test.wav", model_names=models)

        assert m_codec.encode.call_count == 2

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_decode_called_for_each_model(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        models = ["snac_24khz", "snac_32khz"]
        run_benchmark("test.wav", model_names=models)

        assert m_codec.decode.call_count == 2

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_compression_ratio_computed(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark("test.wav", model_names=["snac_24khz"])

        # file_size=44100*5*2=441000, compressed=1200
        expected_ratio = 441000 / 1200
        assert abs(results[0].compression_ratio - expected_ratio) < 0.1

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_device_parameter_passed(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        run_benchmark(
            "test.wav",
            model_names=["snac_24khz"],
            device="cpu",
        )

        encode_kwargs = m_codec.encode.call_args[1]
        assert encode_kwargs["device"] == "cpu"

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_temp_file_cleanup(self, m_aio, m_codec, m_fmt, m_metrics):
        """Verify temp .snac file is cleaned up after benchmark."""
        created_files = []

        def tracking_save(comp, path):
            path.write_bytes(b"\x00" * 100)
            created_files.append(path)
            return path

        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)
        m_fmt.save_snac.side_effect = tracking_save

        from audioquant.benchmark import run_benchmark
        run_benchmark("test.wav", model_names=["snac_24khz"])

        # The temp file should have been unlinked
        for f in created_files:
            assert not f.exists(), f"Temp file {f} was not cleaned up"

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_device_auto_detect(self, m_aio, m_codec, m_fmt, m_metrics):
        """When device is None, detect_device is called."""
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark("test.wav", model_names=["snac_24khz"], device=None)

        assert results[0].device == "cpu"
        m_codec.detect_device.assert_called()

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_two_models_two_results(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_benchmark
        results = run_benchmark("test.wav", model_names=["snac_24khz", "snac_44khz"])

        assert len(results) == 2
        assert results[0].model_name == "snac_24khz"
        assert results[1].model_name == "snac_44khz"


# ===================================================================
# run_batch_benchmark
# ===================================================================

class TestRunBatchBenchmark:
    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_multiple_files(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_batch_benchmark
        paths = [Path("a.wav"), Path("b.wav")]
        results = run_batch_benchmark(paths, model_names=["snac_24khz"])

        assert "a.wav" in results
        assert "b.wav" in results
        assert len(results["a.wav"]) == 1
        assert len(results["b.wav"]) == 1

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_batch_returns_dict(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_batch_benchmark
        results = run_batch_benchmark(
            [Path("test.wav")],
            model_names=["snac_24khz"],
        )

        assert isinstance(results, dict)

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_batch_all_models(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_batch_benchmark
        results = run_batch_benchmark(
            [Path("test.wav")],
            model_names=None,  # all models
        )

        assert len(results["test.wav"]) == len(MODELS)

    @patch(P_METRICS)
    @patch(P_FMT)
    @patch(P_CODEC)
    @patch(P_AUDIO_IO)
    def test_batch_encode_called_per_file_per_model(self, m_aio, m_codec, m_fmt, m_metrics):
        _setup_mocks(m_aio, m_codec, m_fmt, m_metrics)

        from audioquant.benchmark import run_batch_benchmark
        paths = [Path("a.wav"), Path("b.wav")]
        models = ["snac_24khz", "snac_32khz"]
        run_batch_benchmark(paths, model_names=models)

        # 2 files x 2 models = 4 encode calls
        assert m_codec.encode.call_count == 4
