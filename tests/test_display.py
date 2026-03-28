"""Tests for the audioquant display module (Rich terminal output)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console
from rich.progress import Progress

from audioquant.display import (
    _fmt_duration,
    _fmt_size,
    create_progress,
    display_audio_info,
    display_benchmark_table,
    display_compress_result,
    display_decompress_result,
    display_device_info,
    display_snac_info,
)
from audioquant.models import AudioFile, BenchmarkResult, CodecResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _capture(func, *args, **kwargs) -> str:
    """Call a display function while capturing Rich output to a string."""
    buf = StringIO()
    test_console = Console(file=buf, force_terminal=True, width=120)
    with patch("audioquant.display.console", test_console):
        func(*args, **kwargs)
    return buf.getvalue()


def _make_audio_file(
    name: str = "test.wav",
    duration: float = 10.0,
    sr: int = 44100,
    channels: int = 1,
    bit_depth: int = 16,
    file_size: int = 882000,
) -> AudioFile:
    return AudioFile(
        path=Path(name),
        sample_rate=sr,
        channels=channels,
        num_samples=int(sr * duration),
        duration_seconds=duration,
        format="wav",
        bit_depth=bit_depth,
        file_size_bytes=file_size,
    )


def _make_codec_result(
    operation: str = "compress",
    elapsed: float = 1.5,
    in_size: int = 882000,
    out_size: int = 4000,
) -> CodecResult:
    return CodecResult(
        input_file=_make_audio_file(),
        output_path=Path("output.snac"),
        operation=operation,
        model_name="snac_24khz",
        elapsed_seconds=elapsed,
        input_size_bytes=in_size,
        output_size_bytes=out_size,
        device="cpu",
    )


def _make_benchmark_result(
    model: str = "snac_24khz",
    snr: float | None = 25.0,
    pesq: float | None = 3.5,
    spectral: float | None = 0.12,
) -> BenchmarkResult:
    return BenchmarkResult(
        model_name=model,
        audio_file=_make_audio_file(),
        encode_time=0.5,
        decode_time=0.3,
        compressed_size_bytes=1200,
        compression_ratio=200.0,
        snr_db=snr,
        pesq_score=pesq,
        spectral_distance=spectral,
        device="cpu",
    )


# ===================================================================
# display_compress_result
# ===================================================================

class TestDisplayCompressResult:
    def test_shows_ratio(self):
        result = _make_codec_result(operation="compress")
        output = _capture(display_compress_result, result)
        assert "Ratio" in output
        # 882000/4000 = 220.5
        assert "220" in output or "221" in output

    def test_shows_speed(self):
        result = _make_codec_result(operation="compress", elapsed=1.0)
        output = _capture(display_compress_result, result)
        # duration=10, elapsed=1 -> speed=10x
        assert "10.0x" in output

    def test_shows_model(self):
        result = _make_codec_result()
        output = _capture(display_compress_result, result)
        assert "snac_24khz" in output

    def test_shows_device(self):
        result = _make_codec_result()
        output = _capture(display_compress_result, result)
        assert "cpu" in output

    def test_shows_input_output_names(self):
        result = _make_codec_result()
        output = _capture(display_compress_result, result)
        assert "test.wav" in output
        assert "output.snac" in output


# ===================================================================
# display_decompress_result
# ===================================================================

class TestDisplayDecompressResult:
    def test_shows_model(self):
        result = _make_codec_result(operation="decompress")
        output = _capture(display_decompress_result, result)
        assert "snac_24khz" in output

    def test_shows_time(self):
        result = _make_codec_result(operation="decompress", elapsed=2.5)
        output = _capture(display_decompress_result, result)
        assert "2.50" in output

    def test_shows_device(self):
        result = _make_codec_result(operation="decompress")
        output = _capture(display_decompress_result, result)
        assert "cpu" in output

    def test_shows_speed_realtime(self):
        # duration=10, elapsed=0.5 -> 20x
        result = _make_codec_result(operation="decompress", elapsed=0.5)
        output = _capture(display_decompress_result, result)
        assert "20.0x" in output


# ===================================================================
# display_audio_info
# ===================================================================

class TestDisplayAudioInfo:
    def test_shows_all_fields(self):
        info = _make_audio_file(sr=44100, channels=2, bit_depth=16)
        output = _capture(display_audio_info, info)
        assert "44,100" in output
        assert "stereo" in output
        assert "16-bit" in output

    def test_mono(self):
        info = _make_audio_file(channels=1)
        output = _capture(display_audio_info, info)
        assert "mono" in output

    def test_shows_duration(self):
        info = _make_audio_file(duration=65.0)
        output = _capture(display_audio_info, info)
        assert "1:05" in output

    def test_shows_file_size(self):
        info = _make_audio_file(file_size=1024 * 1024 * 5)
        output = _capture(display_audio_info, info)
        assert "5.00 MB" in output

    def test_no_bit_depth(self):
        info = _make_audio_file()
        info.bit_depth = None
        output = _capture(display_audio_info, info)
        assert "bit" not in output.lower() or "Bitrate" in output


# ===================================================================
# display_snac_info
# ===================================================================

class TestDisplaySnacInfo:
    def test_shows_all_header_fields(self):
        info = {
            "model_name": "snac_24khz",
            "version": 1,
            "sample_rate": 24000,
            "original_sample_rate": 44100,
            "channels": 1,
            "duration_seconds": 5.0,
            "num_rvq_levels": 3,
            "token_counts": [100, 200, 400],
            "total_tokens": 700,
            "file_size_bytes": 1500,
        }
        output = _capture(display_snac_info, info)
        assert "snac_24khz" in output
        assert "24,000" in output
        assert "44,100" in output
        assert "700" in output

    def test_shows_level_tokens(self):
        info = {
            "model_name": "snac_32khz",
            "version": 1,
            "sample_rate": 32000,
            "original_sample_rate": 44100,
            "channels": 1,
            "duration_seconds": 3.0,
            "num_rvq_levels": 4,
            "token_counts": [50, 100, 200, 400],
            "total_tokens": 750,
        }
        output = _capture(display_snac_info, info)
        assert "Level 0" in output
        assert "Level 3" in output

    def test_file_size_override(self):
        info = {
            "model_name": "snac_24khz",
            "version": 1,
            "sample_rate": 24000,
            "original_sample_rate": 24000,
            "channels": 1,
            "duration_seconds": 1.0,
            "num_rvq_levels": 3,
            "token_counts": [],
            "total_tokens": 0,
            "file_size_bytes": 0,
        }
        output = _capture(display_snac_info, info, file_size=2048)
        assert "2.0 KB" in output

    def test_empty_token_counts(self):
        info = {
            "model_name": "snac_24khz",
            "version": 1,
            "sample_rate": 24000,
            "original_sample_rate": 24000,
            "channels": 1,
            "duration_seconds": 1.0,
            "num_rvq_levels": 3,
            "token_counts": [],
            "total_tokens": 0,
        }
        output = _capture(display_snac_info, info)
        # Should not crash with empty token_counts
        assert "snac_24khz" in output


# ===================================================================
# display_benchmark_table
# ===================================================================

class TestDisplayBenchmarkTable:
    def test_single_result(self):
        results = [_make_benchmark_result()]
        output = _capture(display_benchmark_table, results)
        assert "snac_24khz" in output
        assert "200:1" in output

    def test_multiple_results(self):
        results = [
            _make_benchmark_result("snac_24khz"),
            _make_benchmark_result("snac_32khz"),
            _make_benchmark_result("snac_44khz"),
        ]
        output = _capture(display_benchmark_table, results)
        assert "snac_24khz" in output
        assert "snac_32khz" in output
        assert "snac_44khz" in output

    def test_none_metrics(self):
        results = [_make_benchmark_result(snr=None, pesq=None, spectral=None)]
        output = _capture(display_benchmark_table, results)
        # Should show "-" for None metrics
        assert "-" in output

    def test_shows_encode_decode_times(self):
        results = [_make_benchmark_result()]
        output = _capture(display_benchmark_table, results)
        assert "0.50" in output  # encode
        assert "0.30" in output  # decode


# ===================================================================
# display_device_info
# ===================================================================

class TestDisplayDeviceInfo:
    def test_cpu(self):
        output = _capture(display_device_info, "cpu")
        assert "CPU" in output

    def test_mps(self):
        output = _capture(display_device_info, "mps")
        assert "MPS" in output
        assert "Apple" in output

    def test_cuda(self):
        with patch("torch.cuda.get_device_name", return_value="NVIDIA RTX 4090"):
            output = _capture(display_device_info, "cuda")
        assert "CUDA" in output
        # Rich may add ANSI style codes around numbers, so check parts separately
        assert "NVIDIA" in output
        assert "RTX" in output
        assert "4090" in output


# ===================================================================
# create_progress
# ===================================================================

class TestCreateProgress:
    def test_returns_progress_instance(self):
        p = create_progress()
        assert isinstance(p, Progress)


# ===================================================================
# _fmt_size
# ===================================================================

class TestFmtSize:
    def test_bytes(self):
        assert _fmt_size(500) == "500 B"

    def test_zero(self):
        assert _fmt_size(0) == "0 B"

    def test_kilobytes(self):
        assert _fmt_size(2048) == "2.0 KB"

    def test_megabytes(self):
        assert _fmt_size(5 * 1024 * 1024) == "5.00 MB"

    def test_gigabytes(self):
        assert _fmt_size(2 * 1024 * 1024 * 1024) == "2.00 GB"

    def test_boundary_kb(self):
        assert _fmt_size(1023) == "1023 B"
        assert _fmt_size(1024) == "1.0 KB"

    def test_large_value(self):
        result = _fmt_size(10 * 1024 * 1024 * 1024)
        assert "GB" in result


# ===================================================================
# _fmt_duration
# ===================================================================

class TestFmtDuration:
    def test_seconds_only(self):
        assert _fmt_duration(45) == "0:45"

    def test_minutes_and_seconds(self):
        assert _fmt_duration(125) == "2:05"

    def test_hours(self):
        assert _fmt_duration(3661) == "1:01:01"

    def test_zero(self):
        assert _fmt_duration(0) == "0:00"

    def test_negative(self):
        assert _fmt_duration(-5) == "0:00"

    def test_fractional(self):
        # int(2.7) = 2
        assert _fmt_duration(2.7) == "0:02"
