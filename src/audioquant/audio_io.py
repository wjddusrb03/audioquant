"""Audio file I/O — reading, writing, resampling, format detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple, Union

from .models import AudioFile

_SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus"}


def read_audio(
    path: Union[str, Path],
    target_sample_rate: Optional[int] = None,
) -> Tuple[Any, int]:
    """Read an audio file and return (tensor, original_sample_rate).

    The returned tensor has shape (1, 1, num_samples) — batch, mono, time.
    Stereo is mixed to mono. Resampled if target_sample_rate is given.
    """
    import torch
    import torchaudio

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format: {ext}. "
            f"Supported: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
        )

    audio, sr = torchaudio.load(str(path))  # (channels, samples)

    original_sr = sr

    # Mix to mono if stereo
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)  # (1, samples)

    # Resample if needed
    if target_sample_rate is not None and sr != target_sample_rate:
        audio = torchaudio.functional.resample(audio, sr, target_sample_rate)
        sr = target_sample_rate

    # Add batch dim: (1, 1, T)
    audio = audio.unsqueeze(0)

    return audio, original_sr


def write_audio(
    tensor: Any,
    path: Union[str, Path],
    sample_rate: int,
    target_sample_rate: Optional[int] = None,
) -> Path:
    """Write a tensor to an audio file.

    Args:
        tensor: Shape (1, 1, T) or (1, T) or (T,).
        path: Output file path (format detected from extension).
        sample_rate: Sample rate of the tensor.
        target_sample_rate: If given, resample before writing.
    """
    import torchaudio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Normalize shape to (1, T)
    if tensor.ndim == 3:
        tensor = tensor.squeeze(0)  # (1, T)
    elif tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)  # (1, T)

    if target_sample_rate is not None and target_sample_rate != sample_rate:
        tensor = torchaudio.functional.resample(
            tensor, sample_rate, target_sample_rate
        )
        sample_rate = target_sample_rate

    torchaudio.save(str(path), tensor, sample_rate)
    return path


def get_audio_info(path: Union[str, Path]) -> AudioFile:
    """Get metadata about an audio file without loading all data."""
    import torch
    import torchaudio

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    file_size = path.stat().st_size

    # torchaudio.info was removed in v2.10+; fall back to torchaudio.load
    if hasattr(torchaudio, "info"):
        info = torchaudio.info(str(path))
        sample_rate = info.sample_rate
        channels = info.num_channels
        num_samples = info.num_frames
        bit_depth = getattr(info, "bits_per_sample", None)
    else:
        audio, sample_rate = torchaudio.load(str(path))
        channels = audio.shape[0]
        num_samples = audio.shape[1]
        bit_depth = None

    duration = num_samples / sample_rate if sample_rate > 0 else 0.0

    return AudioFile(
        path=path,
        sample_rate=sample_rate,
        channels=channels,
        num_samples=num_samples,
        duration_seconds=duration,
        format=path.suffix.lstrip(".").lower(),
        bit_depth=bit_depth,
        file_size_bytes=file_size,
    )


def resample(audio: Any, from_rate: int, to_rate: int) -> Any:
    """Resample audio tensor. No-op if rates are equal."""
    if from_rate == to_rate:
        return audio
    import torchaudio

    return torchaudio.functional.resample(audio, from_rate, to_rate)


def _detect_format(path: Path) -> str:
    """Detect audio format from file extension."""
    ext = path.suffix.lower()
    fmt_map = {
        ".wav": "wav",
        ".mp3": "mp3",
        ".flac": "flac",
        ".ogg": "ogg",
        ".opus": "opus",
    }
    if ext not in fmt_map:
        raise ValueError(f"Unrecognized audio format: {ext}")
    return fmt_map[ext]
