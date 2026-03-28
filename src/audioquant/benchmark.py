"""Cross-model benchmarking — compare SNAC models on audio quality and speed."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .models import MODELS, BenchmarkResult


def run_benchmark(
    audio_path: Union[str, Path],
    model_names: Optional[List[str]] = None,
    device: Optional[str] = None,
    include_metrics: bool = True,
) -> List[BenchmarkResult]:
    """Benchmark one or more models against a single audio file.

    Args:
        audio_path: Path to the input audio file.
        model_names: Models to benchmark (default: all three).
        device: Device to use (auto-detect if None).
        include_metrics: Whether to compute quality metrics.

    Returns:
        List of BenchmarkResult, one per model.
    """
    from . import audio_io, codec, format as fmt, metrics

    if model_names is None:
        model_names = list(MODELS.keys())

    audio_info = audio_io.get_audio_info(audio_path)
    results = []

    for model_name in model_names:
        info = MODELS[model_name]

        # Read and resample audio
        audio_tensor, original_sr = audio_io.read_audio(
            audio_path, target_sample_rate=info.sample_rate
        )

        # Encode
        t0 = time.perf_counter()
        compressed = codec.encode(
            audio_tensor,
            model_name=model_name,
            device=device,
            original_sample_rate=original_sr,
        )
        encode_time = time.perf_counter() - t0

        # Save to temp file to measure size
        with tempfile.NamedTemporaryFile(suffix=".snac", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        fmt.save_snac(compressed, tmp_path)
        compressed_size = tmp_path.stat().st_size

        # Decode
        t0 = time.perf_counter()
        reconstructed = codec.decode(compressed, device=device)
        decode_time = time.perf_counter() - t0

        # Compression ratio
        ratio = audio_info.file_size_bytes / compressed_size if compressed_size > 0 else 0.0

        # Quality metrics
        snr_db = None
        pesq_val = None
        spec_dist = None

        if include_metrics:
            snr_db = metrics.snr(audio_tensor, reconstructed)
            spec_dist = metrics.spectral_distance(
                audio_tensor, reconstructed, info.sample_rate
            )
            pesq_val = metrics.pesq_score(
                audio_tensor, reconstructed, info.sample_rate
            )

        # Clean up temp file
        try:
            tmp_path.unlink()
        except OSError:
            pass

        actual_device = device or codec.detect_device()

        results.append(
            BenchmarkResult(
                model_name=model_name,
                audio_file=audio_info,
                encode_time=encode_time,
                decode_time=decode_time,
                compressed_size_bytes=compressed_size,
                compression_ratio=ratio,
                snr_db=snr_db,
                pesq_score=pesq_val,
                spectral_distance=spec_dist,
                device=actual_device,
            )
        )

    return results


def run_batch_benchmark(
    audio_paths: List[Union[str, Path]],
    model_names: Optional[List[str]] = None,
    device: Optional[str] = None,
) -> Dict[str, List[BenchmarkResult]]:
    """Run benchmarks across multiple audio files.

    Returns:
        Dict keyed by audio filename -> list of BenchmarkResult.
    """
    results = {}
    for path in audio_paths:
        path = Path(path)
        results[path.name] = run_benchmark(
            path, model_names=model_names, device=device
        )
    return results
