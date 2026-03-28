"""Chunked encoding/decoding for large files or real-time use cases."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

import numpy as np

from .models import MODELS, CompressedAudio, StreamConfig


def encode_streaming(
    audio_path: Union[str, Path],
    model_name: str = "snac_24khz",
    config: Optional[StreamConfig] = None,
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> CompressedAudio:
    """Encode a large audio file in chunks to manage memory.

    Args:
        audio_path: Path to audio file.
        model_name: SNAC model variant.
        config: Streaming configuration.
        device: Device override.
        progress_callback: Called with fraction complete (0.0 to 1.0).

    Returns:
        Merged CompressedAudio from all chunks.
    """
    from . import audio_io, codec

    if config is None:
        config = StreamConfig(model_name=model_name)
    if device is not None:
        config.device = device

    info = MODELS[model_name]
    chunk_samples = int(config.chunk_duration_seconds * info.sample_rate)

    # Align chunk to downsampling factor
    dsf = info.downsampling_factor
    chunk_samples = (chunk_samples // dsf) * dsf
    if chunk_samples == 0:
        chunk_samples = dsf

    # Read full audio (resampled to model rate)
    audio_tensor, original_sr = audio_io.read_audio(
        audio_path, target_sample_rate=info.sample_rate
    )

    total_samples = audio_tensor.shape[-1]
    num_chunks = math.ceil(total_samples / chunk_samples)

    all_codes: Optional[List[List[np.ndarray]]] = None
    channels = 1  # already mono after read_audio

    for i in range(num_chunks):
        start = i * chunk_samples
        end = min(start + chunk_samples, total_samples)
        chunk = audio_tensor[:, :, start:end]

        compressed_chunk = codec.encode(
            chunk,
            model_name=model_name,
            device=config.device,
            original_sample_rate=original_sr,
            channels=channels,
        )

        if all_codes is None:
            all_codes = [[c] for c in compressed_chunk.codes]
        else:
            for level_idx, c in enumerate(compressed_chunk.codes):
                all_codes[level_idx].append(c)

        if progress_callback is not None:
            progress_callback((i + 1) / num_chunks)

    # Merge codes across chunks
    if all_codes is None:
        merged_codes = []
    else:
        merged_codes = [
            np.concatenate(level_chunks) for level_chunks in all_codes
        ]

    duration = total_samples / info.sample_rate

    return CompressedAudio(
        codes=merged_codes,
        model_name=model_name,
        sample_rate=info.sample_rate,
        original_sample_rate=original_sr,
        num_samples=total_samples,
        channels=channels,
        duration_seconds=duration,
    )


def decode_streaming(
    compressed: CompressedAudio,
    output_path: Union[str, Path],
    config: Optional[StreamConfig] = None,
    device: Optional[str] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Path:
    """Decode compressed audio in chunks and write to file.

    Args:
        compressed: CompressedAudio to decode.
        output_path: Path to write decoded audio.
        config: Streaming configuration.
        device: Device override.
        progress_callback: Called with fraction complete (0.0 to 1.0).

    Returns:
        Path to the output file.
    """
    import torch

    from . import audio_io, codec

    if config is None:
        config = StreamConfig(model_name=compressed.model_name)
    if device is not None:
        config.device = device

    info = MODELS[compressed.model_name]
    chunk_seconds = config.chunk_duration_seconds

    # Compute tokens per chunk for each RVQ level
    tokens_per_chunk = [int(rate * chunk_seconds) for rate in info.token_rates]

    # Split codes into chunks
    code_chunks = _split_codes(compressed.codes, tokens_per_chunk)
    num_chunks = len(code_chunks)

    audio_chunks = []
    overlap_samples = int(config.overlap_seconds * info.sample_rate)

    for i, chunk_codes in enumerate(code_chunks):
        chunk_compressed = CompressedAudio(
            codes=chunk_codes,
            model_name=compressed.model_name,
            sample_rate=compressed.sample_rate,
            original_sample_rate=compressed.original_sample_rate,
            num_samples=int(chunk_seconds * info.sample_rate),
            channels=compressed.channels,
            duration_seconds=chunk_seconds,
        )

        audio_chunk = codec.decode(chunk_compressed, device=config.device)
        audio_chunks.append(audio_chunk.squeeze())  # (T,)

        if progress_callback is not None:
            progress_callback((i + 1) / num_chunks)

    # Concatenate with crossfade
    if not audio_chunks:
        result = torch.zeros(1, 1, 0)
    elif len(audio_chunks) == 1:
        result = audio_chunks[0].unsqueeze(0).unsqueeze(0)
    else:
        merged = audio_chunks[0]
        for i in range(1, len(audio_chunks)):
            if overlap_samples > 0 and len(merged) >= overlap_samples and len(audio_chunks[i]) >= overlap_samples:
                merged = _crossfade(merged, audio_chunks[i], overlap_samples)
            else:
                merged = torch.cat([merged, audio_chunks[i]])
        result = merged.unsqueeze(0).unsqueeze(0)

    # Trim to original length
    result = result[:, :, : compressed.num_samples]

    return audio_io.write_audio(result, output_path, compressed.sample_rate)


def _split_codes(
    codes: List[np.ndarray],
    tokens_per_chunk: List[int],
) -> List[List[np.ndarray]]:
    """Split code arrays into chunks based on token rates."""
    if not codes:
        return []

    # Determine number of chunks from the first level
    total_tokens_0 = len(codes[0])
    tpc_0 = tokens_per_chunk[0]
    if tpc_0 == 0:
        return []

    num_chunks = math.ceil(total_tokens_0 / tpc_0)

    result = []
    for chunk_idx in range(num_chunks):
        chunk_codes = []
        for level_idx, level_codes in enumerate(codes):
            tpc = tokens_per_chunk[level_idx] if level_idx < len(tokens_per_chunk) else tpc_0
            start = chunk_idx * tpc
            end = min(start + tpc, len(level_codes))
            chunk_codes.append(level_codes[start:end])
        result.append(chunk_codes)

    return result


def _crossfade(chunk_a: Any, chunk_b: Any, overlap_samples: int) -> Any:
    """Apply linear crossfade between two audio chunks."""
    import torch

    # Guard: if overlap is too large, just concatenate without crossfade
    if overlap_samples <= 0 or overlap_samples >= len(chunk_a) or overlap_samples >= len(chunk_b):
        return torch.cat([chunk_a, chunk_b])

    fade_out = torch.linspace(1.0, 0.0, overlap_samples)
    fade_in = torch.linspace(0.0, 1.0, overlap_samples)

    # Blend the overlap region
    a_end = chunk_a[-overlap_samples:]
    b_start = chunk_b[:overlap_samples]
    blended = a_end * fade_out + b_start * fade_in

    return torch.cat([chunk_a[:-overlap_samples], blended, chunk_b[overlap_samples:]])
