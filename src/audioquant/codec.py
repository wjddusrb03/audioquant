"""Core SNAC codec wrapper — all PyTorch/SNAC interaction goes through here."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .models import MODELS, CompressedAudio, ModelInfo

# Model cache: (model_name, device) -> model instance
_model_cache: Dict[Tuple[str, str], Any] = {}


def detect_device() -> str:
    """Auto-detect the best available device."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(
    model_name: str = "snac_24khz",
    device: Optional[str] = None,
) -> Tuple[Any, str]:
    """Load a SNAC model (cached)."""
    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model: {model_name!r}. "
            f"Choose from: {', '.join(MODELS.keys())}"
        )

    if device is None:
        device = detect_device()

    cache_key = (model_name, device)
    if cache_key in _model_cache:
        return _model_cache[cache_key], device

    import torch
    from snac import SNAC

    hub_id = MODELS[model_name].hub_id
    model = SNAC.from_pretrained(hub_id).eval().to(device)
    _model_cache[cache_key] = model
    return model, device


def clear_cache() -> None:
    """Clear the model cache."""
    _model_cache.clear()


def encode(
    audio_tensor: Any,
    model_name: str = "snac_24khz",
    device: Optional[str] = None,
    original_sample_rate: Optional[int] = None,
    channels: int = 1,
) -> CompressedAudio:
    """Encode an audio tensor to SNAC tokens.

    Args:
        audio_tensor: Tensor of shape (1, 1, num_samples).
        model_name: SNAC model variant.
        device: Device to use (auto-detected if None).
        original_sample_rate: Source file's original sample rate.
        channels: Original channel count.

    Returns:
        CompressedAudio with token codes.
    """
    import torch

    model, device = load_model(model_name, device)
    info = MODELS[model_name]

    # Ensure correct shape: (1, 1, T)
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.ndim == 2:
        audio_tensor = audio_tensor.unsqueeze(0)

    num_samples = audio_tensor.shape[-1]
    if num_samples == 0:
        raise ValueError("Audio is empty")

    # Pad to be divisible by downsampling factor
    dsf = info.downsampling_factor
    remainder = num_samples % dsf
    if remainder != 0:
        pad_size = dsf - remainder
        audio_tensor = torch.nn.functional.pad(audio_tensor, (0, pad_size))

    audio_tensor = audio_tensor.to(device)

    with torch.inference_mode():
        codes = model.encode(audio_tensor)

    # Convert to numpy for serialization
    codes_np = [c.cpu().numpy().flatten().astype(np.uint16) for c in codes]

    duration = num_samples / info.sample_rate

    return CompressedAudio(
        codes=codes_np,
        model_name=model_name,
        sample_rate=info.sample_rate,
        original_sample_rate=original_sample_rate or info.sample_rate,
        num_samples=num_samples,
        channels=channels,
        duration_seconds=duration,
    )


def decode(
    compressed: CompressedAudio,
    device: Optional[str] = None,
) -> Any:
    """Decode SNAC tokens back to audio.

    Returns:
        Tensor of shape (1, 1, num_samples).
    """
    import torch

    model, device = load_model(compressed.model_name, device)

    # Convert numpy arrays back to torch tensors
    codes_torch = [
        torch.from_numpy(c.astype(np.int64)).unsqueeze(0).to(device)
        for c in compressed.codes
    ]

    with torch.inference_mode():
        audio = model.decode(codes_torch)

    # Trim padding
    audio = audio[:, :, : compressed.num_samples]

    return audio.cpu()


def get_model_info(model_name: str) -> ModelInfo:
    """Get metadata about a SNAC model."""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name!r}")
    return MODELS[model_name]
