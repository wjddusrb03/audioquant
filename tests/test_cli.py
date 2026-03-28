"""Tests for the audioquant CLI (click commands)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest
from click.testing import CliRunner

from audioquant.cli import main
from audioquant.models import AudioFile, BenchmarkResult, CompressedAudio

# Pre-import submodules so they exist as attributes of the audioquant package for patching
import audioquant.audio_io  # noqa: E402
import audioquant.codec  # noqa: E402
import audioquant.format  # noqa: E402
import audioquant.streaming  # noqa: E402
import audioquant.benchmark  # noqa: E402
import audioquant.display  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_audio_file(path: Path, duration: float = 5.0) -> AudioFile:
    """Build a fake AudioFile dataclass."""
    return AudioFile(
        path=path,
        sample_rate=24000,
        channels=1,
        num_samples=int(24000 * duration),
        duration_seconds=duration,
        format="wav",
        bit_depth=16,
        file_size_bytes=int(24000 * duration * 2),
    )


def _make_compressed_audio(model: str = "snac_24khz") -> CompressedAudio:
    """Build a fake CompressedAudio."""
    return CompressedAudio(
        codes=[np.zeros(100, dtype=np.uint16) for _ in range(3)],
        model_name=model,
        sample_rate=24000,
        original_sample_rate=44100,
        num_samples=24000 * 5,
        channels=1,
        duration_seconds=5.0,
    )


def _make_benchmark_result(model: str = "snac_24khz") -> BenchmarkResult:
    """Build a fake BenchmarkResult."""
    return BenchmarkResult(
        model_name=model,
        audio_file=_make_audio_file(Path("test.wav")),
        encode_time=0.5,
        decode_time=0.3,
        compressed_size_bytes=1200,
        compression_ratio=200.0,
        snr_db=25.0,
        pesq_score=3.5,
        spectral_distance=0.12,
        device="cpu",
    )


# Patch targets: since cli.py uses local imports (from . import audio_io, codec, ...),
# we patch the audioquant submodules themselves.
P_AUDIO_IO = "audioquant.audio_io"
P_CODEC = "audioquant.codec"
P_FMT = "audioquant.format"
P_STREAMING = "audioquant.streaming"
P_BENCHMARK = "audioquant.benchmark"
P_DISPLAY = "audioquant.display"


def _patch_compress_deps(audio_info, compressed, long_audio=False):
    """Return a dict of patches suitable for the compress command."""
    patches = {}

    m_aio = MagicMock()
    m_aio.get_audio_info.return_value = audio_info
    m_aio.read_audio.return_value = (MagicMock(), 44100)
    patches["aio"] = patch(P_AUDIO_IO, m_aio)

    m_codec = MagicMock()
    m_codec.detect_device.return_value = "cpu"
    m_codec.encode.return_value = compressed
    patches["codec"] = patch(P_CODEC, m_codec)

    m_fmt = MagicMock()
    patches["fmt"] = patch(P_FMT, m_fmt)

    m_streaming = MagicMock()
    m_streaming.encode_streaming.return_value = compressed
    patches["streaming"] = patch(P_STREAMING, m_streaming)

    m_display = MagicMock()
    m_console = MagicMock()
    m_console.status.return_value.__enter__ = MagicMock()
    m_console.status.return_value.__exit__ = MagicMock(return_value=False)
    m_display.console = m_console
    m_display.display_compress_result = MagicMock()
    m_display.display_device_info = MagicMock()

    # create_progress needs to return a context manager
    mock_progress = MagicMock()
    mock_progress.__enter__ = MagicMock(return_value=mock_progress)
    mock_progress.__exit__ = MagicMock(return_value=False)
    mock_progress.add_task.return_value = 0
    m_display.create_progress.return_value = mock_progress

    patches["display"] = patch(P_DISPLAY, m_display)

    return patches, {
        "aio": m_aio,
        "codec": m_codec,
        "fmt": m_fmt,
        "streaming": m_streaming,
        "display": m_display,
    }


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def tmp_wav(tmp_path):
    """Create a temp .wav file (empty but existing)."""
    p = tmp_path / "input.wav"
    p.write_bytes(b"\x00" * 100)
    return p


@pytest.fixture
def tmp_snac(tmp_path):
    """Create a temp .snac file (empty but existing)."""
    p = tmp_path / "input.snac"
    p.write_bytes(b"\x00" * 100)
    return p


# ===================================================================
# main group
# ===================================================================

class TestMainGroup:
    def test_version(self, runner):
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "audioquant" in result.output
        assert "0.1.0" in result.output

    def test_help(self, runner):
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "AudioQuant" in result.output
        assert "compress" in result.output
        assert "decompress" in result.output

    def test_no_args_shows_usage(self, runner):
        result = runner.invoke(main, [])
        # Click group without invoke_without_command returns exit code 2
        assert result.exit_code in (0, 2)
        assert "Usage" in result.output or "AudioQuant" in result.output


# ===================================================================
# compress
# ===================================================================

class TestCompress:
    def test_help(self, runner):
        result = runner.invoke(main, ["compress", "--help"])
        assert result.exit_code == 0
        assert "Compress" in result.output
        assert "--model" in result.output
        assert "--device" in result.output

    def test_compress_basic(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, [
                "compress", str(tmp_wav), "-o", str(out_snac)
            ])
            assert result.exit_code == 0, result.output + (result.exception and str(result.exception) or "")

    def test_compress_with_model_option(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio("snac_32khz")
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, [
                "compress", str(tmp_wav), "-m", "snac_32khz", "-o", str(out_snac)
            ])
            assert result.exit_code == 0, result.output

    def test_compress_with_device_option(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, [
                "compress", str(tmp_wav), "-d", "cpu", "-o", str(out_snac)
            ])
            assert result.exit_code == 0, result.output

    def test_compress_default_output(self, runner, tmp_wav):
        expected_out = tmp_wav.with_suffix(".snac")
        expected_out.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, ["compress", str(tmp_wav)])
            assert result.exit_code == 0, result.output
            # save_snac should have been called with .snac path
            mocks["fmt"].save_snac.assert_called_once()
            call_path = mocks["fmt"].save_snac.call_args[0][1]
            assert Path(call_path) == expected_out

    def test_compress_nonexistent_input(self, runner):
        result = runner.invoke(main, ["compress", "/nonexistent/file.wav"])
        assert result.exit_code != 0

    def test_compress_invalid_model(self, runner, tmp_wav):
        result = runner.invoke(main, [
            "compress", str(tmp_wav), "-m", "invalid_model"
        ])
        assert result.exit_code != 0

    def test_compress_invalid_device(self, runner, tmp_wav):
        result = runner.invoke(main, [
            "compress", str(tmp_wav), "-d", "tpu"
        ])
        assert result.exit_code != 0

    def test_compress_calls_encode(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            runner.invoke(main, [
                "compress", str(tmp_wav), "-o", str(out_snac)
            ])
            mocks["codec"].encode.assert_called_once()

    def test_compress_calls_save_snac(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            runner.invoke(main, [
                "compress", str(tmp_wav), "-o", str(out_snac)
            ])
            mocks["fmt"].save_snac.assert_called_once_with(compressed, out_snac)

    def test_compress_streaming_for_long_audio(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav, duration=60.0)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, [
                "compress", str(tmp_wav), "-o", str(out_snac)
            ])
            assert result.exit_code == 0, result.output
            mocks["streaming"].encode_streaming.assert_called_once()

    def test_compress_no_progress_flag(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav, duration=60.0)
        compressed = _make_compressed_audio()
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, [
                "compress", str(tmp_wav), "--no-progress", "-o", str(out_snac)
            ])
            assert result.exit_code == 0, result.output
            # Should NOT call streaming
            mocks["streaming"].encode_streaming.assert_not_called()
            # Should call codec.encode directly
            mocks["codec"].encode.assert_called_once()

    def test_compress_model_44khz(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)
        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio("snac_44khz")
        patches, mocks = _patch_compress_deps(audio_info, compressed)

        with patches["aio"], patches["codec"], patches["fmt"], \
             patches["streaming"], patches["display"]:
            result = runner.invoke(main, [
                "compress", str(tmp_wav), "-m", "snac_44khz", "-o", str(out_snac)
            ])
            assert result.exit_code == 0, result.output


# ===================================================================
# decompress
# ===================================================================

class TestDecompress:
    def test_help(self, runner):
        result = runner.invoke(main, ["decompress", "--help"])
        assert result.exit_code == 0
        assert "Decompress" in result.output
        assert "--format" in result.output

    def _run_decompress(self, runner, tmp_snac, tmp_path, extra_args=None):
        out_wav = tmp_path / "output.wav"
        out_wav.write_bytes(b"\x00" * 200)

        snac_info = {
            "model_name": "snac_24khz",
            "sample_rate": 24000,
            "original_sample_rate": 44100,
            "channels": 1,
            "num_samples": 120000,
            "duration_seconds": 5.0,
        }
        compressed = _make_compressed_audio()

        m_aio = MagicMock()
        m_codec = MagicMock()
        m_codec.detect_device.return_value = "cpu"
        m_codec.decode.return_value = MagicMock()
        m_fmt = MagicMock()
        m_fmt.get_snac_info.return_value = snac_info
        m_fmt.load_snac.return_value = compressed

        m_display = MagicMock()
        m_console = MagicMock()
        m_console.status.return_value.__enter__ = MagicMock()
        m_console.status.return_value.__exit__ = MagicMock(return_value=False)
        m_display.console = m_console
        m_display.display_decompress_result = MagicMock()
        m_display.display_device_info = MagicMock()

        args = ["decompress", str(tmp_snac), "-o", str(out_wav)]
        if extra_args:
            args.extend(extra_args)

        with patch(P_AUDIO_IO, m_aio), \
             patch(P_CODEC, m_codec), \
             patch(P_FMT, m_fmt), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, args)

        return result, m_aio, m_codec, m_fmt, m_display

    def test_decompress_basic(self, runner, tmp_snac, tmp_path):
        result, *_ = self._run_decompress(runner, tmp_snac, tmp_path)
        assert result.exit_code == 0, result.output

    def test_decompress_with_format_option(self, runner, tmp_snac, tmp_path):
        out_flac = tmp_path / "output.flac"
        out_flac.write_bytes(b"\x00" * 200)

        snac_info = {
            "model_name": "snac_24khz",
            "sample_rate": 24000,
            "original_sample_rate": 44100,
            "channels": 1,
            "num_samples": 120000,
            "duration_seconds": 5.0,
        }
        compressed = _make_compressed_audio()

        m_aio = MagicMock()
        m_codec = MagicMock()
        m_codec.detect_device.return_value = "cpu"
        m_codec.decode.return_value = MagicMock()
        m_fmt = MagicMock()
        m_fmt.get_snac_info.return_value = snac_info
        m_fmt.load_snac.return_value = compressed

        m_display = MagicMock()
        m_console = MagicMock()
        m_console.status.return_value.__enter__ = MagicMock()
        m_console.status.return_value.__exit__ = MagicMock(return_value=False)
        m_display.console = m_console

        with patch(P_AUDIO_IO, m_aio), \
             patch(P_CODEC, m_codec), \
             patch(P_FMT, m_fmt), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "decompress", str(tmp_snac), "--format", "flac", "-o", str(out_flac)
            ])
        assert result.exit_code == 0, result.output

    def test_decompress_nonexistent_input(self, runner):
        result = runner.invoke(main, ["decompress", "/nonexistent/file.snac"])
        assert result.exit_code != 0

    def test_decompress_default_output(self, runner, tmp_snac):
        expected_out = tmp_snac.with_suffix(".wav")
        expected_out.write_bytes(b"\x00" * 200)

        snac_info = {
            "model_name": "snac_24khz",
            "sample_rate": 24000,
            "original_sample_rate": 44100,
            "channels": 1,
            "num_samples": 120000,
            "duration_seconds": 5.0,
        }
        compressed = _make_compressed_audio()

        m_aio = MagicMock()
        m_codec = MagicMock()
        m_codec.detect_device.return_value = "cpu"
        m_codec.decode.return_value = MagicMock()
        m_fmt = MagicMock()
        m_fmt.get_snac_info.return_value = snac_info
        m_fmt.load_snac.return_value = compressed

        m_display = MagicMock()
        m_console = MagicMock()
        m_console.status.return_value.__enter__ = MagicMock()
        m_console.status.return_value.__exit__ = MagicMock(return_value=False)
        m_display.console = m_console

        with patch(P_AUDIO_IO, m_aio), \
             patch(P_CODEC, m_codec), \
             patch(P_FMT, m_fmt), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, ["decompress", str(tmp_snac)])
        assert result.exit_code == 0, result.output

    def test_decompress_calls_decode(self, runner, tmp_snac, tmp_path):
        result, _, m_codec, m_fmt, _ = self._run_decompress(runner, tmp_snac, tmp_path)
        compressed = m_fmt.load_snac.return_value
        m_codec.decode.assert_called_once_with(compressed, device="cpu")

    def test_decompress_invalid_format(self, runner, tmp_snac):
        result = runner.invoke(main, [
            "decompress", str(tmp_snac), "--format", "xyz"
        ])
        assert result.exit_code != 0


# ===================================================================
# info
# ===================================================================

class TestInfo:
    def test_help(self, runner):
        result = runner.invoke(main, ["info", "--help"])
        assert result.exit_code == 0
        assert "Display information" in result.output

    def test_info_snac_file(self, runner, tmp_snac):
        snac_info = {
            "model_name": "snac_24khz",
            "version": 1,
            "sample_rate": 24000,
            "original_sample_rate": 44100,
            "channels": 1,
            "num_samples": 120000,
            "duration_seconds": 5.0,
            "num_rvq_levels": 3,
            "token_counts": [100, 200, 400],
            "total_tokens": 700,
            "file_size_bytes": 1400,
        }

        m_fmt = MagicMock()
        m_fmt.get_snac_info.return_value = snac_info
        mock_display_snac = MagicMock()

        with patch(P_FMT, m_fmt), \
             patch(P_AUDIO_IO, MagicMock()), \
             patch("audioquant.display.display_snac_info", mock_display_snac):
            result = runner.invoke(main, ["info", str(tmp_snac)])
        assert result.exit_code == 0, result.output
        mock_display_snac.assert_called_once_with(snac_info)

    def test_info_wav_file(self, runner, tmp_wav):
        audio_info = _make_audio_file(tmp_wav)

        m_aio = MagicMock()
        m_aio.get_audio_info.return_value = audio_info
        mock_display_audio = MagicMock()

        with patch(P_AUDIO_IO, m_aio), \
             patch(P_FMT, MagicMock()), \
             patch("audioquant.display.display_audio_info", mock_display_audio):
            result = runner.invoke(main, ["info", str(tmp_wav)])
        assert result.exit_code == 0, result.output
        mock_display_audio.assert_called_once_with(audio_info)

    def test_info_nonexistent(self, runner):
        result = runner.invoke(main, ["info", "/nonexistent/file.wav"])
        assert result.exit_code != 0


# ===================================================================
# compare
# ===================================================================

class TestCompare:
    def test_help(self, runner):
        result = runner.invoke(main, ["compare", "--help"])
        assert result.exit_code == 0
        assert "Compare" in result.output
        assert "--models" in result.output

    def test_compare_json_output(self, runner, tmp_wav):
        results = [_make_benchmark_result("snac_24khz")]

        m_bench = MagicMock()
        m_bench.run_benchmark.return_value = results
        m_display = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "compare", str(tmp_wav), "--json"
            ])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert isinstance(data, list)
        assert data[0]["model"] == "snac_24khz"

    def test_compare_with_models_option(self, runner, tmp_wav):
        results = [_make_benchmark_result("snac_24khz")]

        m_bench = MagicMock()
        m_bench.run_benchmark.return_value = results
        m_display = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "compare", str(tmp_wav), "-m", "snac_24khz,snac_32khz"
            ])
        assert result.exit_code == 0, result.output
        call_kwargs = m_bench.run_benchmark.call_args
        model_names = call_kwargs[1].get("model_names") or call_kwargs[0][1]
        assert "snac_24khz" in model_names
        assert "snac_32khz" in model_names

    def test_compare_table_output(self, runner, tmp_wav):
        results = [_make_benchmark_result("snac_24khz")]

        m_bench = MagicMock()
        m_bench.run_benchmark.return_value = results
        mock_display_table = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch("audioquant.display.display_benchmark_table", mock_display_table):
            result = runner.invoke(main, ["compare", str(tmp_wav)])
        assert result.exit_code == 0, result.output
        mock_display_table.assert_called_once_with(results)

    def test_compare_no_metrics(self, runner, tmp_wav):
        results = [_make_benchmark_result("snac_24khz")]

        m_bench = MagicMock()
        m_bench.run_benchmark.return_value = results
        m_display = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "compare", str(tmp_wav), "--no-metrics"
            ])
        assert result.exit_code == 0, result.output
        call_kwargs = m_bench.run_benchmark.call_args[1]
        assert call_kwargs["include_metrics"] is False


# ===================================================================
# benchmark
# ===================================================================

class TestBenchmark:
    def test_help(self, runner):
        result = runner.invoke(main, ["benchmark", "--help"])
        assert result.exit_code == 0
        assert "Benchmark" in result.output

    def test_benchmark_json_output(self, runner, tmp_wav):
        batch_results = {
            tmp_wav.name: [_make_benchmark_result("snac_24khz")]
        }

        m_bench = MagicMock()
        m_bench.run_batch_benchmark.return_value = batch_results
        m_display = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "benchmark", str(tmp_wav), "--json"
            ])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert tmp_wav.name in data

    def test_benchmark_table_output(self, runner, tmp_wav):
        batch_results = {
            tmp_wav.name: [_make_benchmark_result("snac_24khz")]
        }

        m_bench = MagicMock()
        m_bench.run_batch_benchmark.return_value = batch_results
        mock_display_table = MagicMock()
        mock_console = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch("audioquant.display.display_benchmark_table", mock_display_table), \
             patch("audioquant.display.console", mock_console):
            result = runner.invoke(main, ["benchmark", str(tmp_wav)])
        assert result.exit_code == 0, result.output
        mock_display_table.assert_called_once()

    def test_benchmark_multiple_files(self, runner, tmp_wav, tmp_path):
        wav2 = tmp_path / "input2.wav"
        wav2.write_bytes(b"\x00" * 100)

        batch_results = {
            tmp_wav.name: [_make_benchmark_result()],
            wav2.name: [_make_benchmark_result()],
        }

        m_bench = MagicMock()
        m_bench.run_batch_benchmark.return_value = batch_results
        m_display = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "benchmark", str(tmp_wav), str(wav2), "--json"
            ])
        assert result.exit_code == 0, result.output

    def test_benchmark_with_models_option(self, runner, tmp_wav):
        batch_results = {
            tmp_wav.name: [_make_benchmark_result()]
        }

        m_bench = MagicMock()
        m_bench.run_batch_benchmark.return_value = batch_results
        m_display = MagicMock()

        with patch(P_BENCHMARK, m_bench), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "benchmark", str(tmp_wav), "-m", "snac_24khz", "--json"
            ])
        assert result.exit_code == 0, result.output
        call_kwargs = m_bench.run_batch_benchmark.call_args[1]
        assert call_kwargs["model_names"] == ["snac_24khz"]


# ===================================================================
# stream
# ===================================================================

class TestStream:
    def test_help(self, runner):
        result = runner.invoke(main, ["stream", "--help"])
        assert result.exit_code == 0
        assert "--chunk-duration" in result.output

    def test_stream_basic(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)

        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()

        m_aio = MagicMock()
        m_aio.get_audio_info.return_value = audio_info
        m_codec = MagicMock()
        m_codec.detect_device.return_value = "cpu"
        m_fmt = MagicMock()
        m_streaming = MagicMock()
        m_streaming.encode_streaming.return_value = compressed

        m_display = MagicMock()
        mock_progress = MagicMock()
        mock_progress.__enter__ = MagicMock(return_value=mock_progress)
        mock_progress.__exit__ = MagicMock(return_value=False)
        mock_progress.add_task.return_value = 0
        m_display.create_progress.return_value = mock_progress
        m_display.console = MagicMock()

        with patch(P_AUDIO_IO, m_aio), \
             patch(P_CODEC, m_codec), \
             patch(P_FMT, m_fmt), \
             patch(P_STREAMING, m_streaming), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "stream", str(tmp_wav), "-o", str(out_snac)
            ])
        assert result.exit_code == 0, result.output
        m_streaming.encode_streaming.assert_called_once()

    def test_stream_with_all_options(self, runner, tmp_wav, tmp_path):
        out_snac = tmp_path / "output.snac"
        out_snac.write_bytes(b"\x00" * 50)

        audio_info = _make_audio_file(tmp_wav)
        compressed = _make_compressed_audio()

        m_aio = MagicMock()
        m_aio.get_audio_info.return_value = audio_info
        m_codec = MagicMock()
        m_codec.detect_device.return_value = "cpu"
        m_fmt = MagicMock()
        m_streaming = MagicMock()
        m_streaming.encode_streaming.return_value = compressed

        m_display = MagicMock()
        mock_progress = MagicMock()
        mock_progress.__enter__ = MagicMock(return_value=mock_progress)
        mock_progress.__exit__ = MagicMock(return_value=False)
        mock_progress.add_task.return_value = 0
        m_display.create_progress.return_value = mock_progress
        m_display.console = MagicMock()

        with patch(P_AUDIO_IO, m_aio), \
             patch(P_CODEC, m_codec), \
             patch(P_FMT, m_fmt), \
             patch(P_STREAMING, m_streaming), \
             patch(P_DISPLAY, m_display):
            result = runner.invoke(main, [
                "stream", str(tmp_wav),
                "-o", str(out_snac),
                "-m", "snac_44khz",
                "--chunk-duration", "2.0",
                "-d", "cpu",
            ])
        assert result.exit_code == 0, result.output

    def test_stream_requires_output(self, runner, tmp_wav):
        """--output is required for stream."""
        result = runner.invoke(main, ["stream", str(tmp_wav)])
        assert result.exit_code != 0

    def test_stream_nonexistent_input(self, runner):
        result = runner.invoke(main, [
            "stream", "/nonexistent/file.wav", "-o", "out.snac"
        ])
        assert result.exit_code != 0
