"""Custom .snac binary file format — save and load compressed audio tokens.

Format specification (v1):
    Offset  Size  Description
    ------  ----  -----------
    0       4     Magic bytes: b"SNAC"
    4       1     Format version: 0x01
    5       1     Number of RVQ levels (3 or 4)
    6       16    Model name (UTF-8, null-padded)
    22      4     Model sample rate (uint32 LE)
    26      4     Original sample rate (uint32 LE)
    30      4     Number of audio samples at model rate (uint32 LE)
    34      1     Original channels (uint8)
    35      4     Duration in milliseconds (uint32 LE)
    39      1     Bits per token (uint8, always 12 for SNAC's 4096 codebook)
    40      4     Reserved (zeros)
    --- HEADER: 44 bytes ---

    For each RVQ level:
        4 bytes: number of tokens (uint32 LE)
        N × 2 bytes: token values as uint16 LE
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .models import CompressedAudio

MAGIC = b"SNAC"
FORMAT_VERSION = 1
HEADER_SIZE = 44
BITS_PER_TOKEN = 12


def _truncate_utf8(text: str, max_bytes: int) -> bytes:
    """Truncate a string to at most *max_bytes* of UTF-8 without cutting mid-character."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return encoded
    truncated = encoded[:max_bytes]
    # Walk back until we have valid UTF-8 (at most 3 bytes for a 4-byte char)
    while max_bytes > 0:
        try:
            truncated.decode("utf-8")
            return truncated
        except UnicodeDecodeError:
            max_bytes -= 1
            truncated = encoded[:max_bytes]
    return b""


def save_snac(compressed: CompressedAudio, path: Union[str, Path]) -> Path:
    """Save compressed audio to a .snac file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    duration_ms = int(compressed.duration_seconds * 1000)
    model_name_bytes = _truncate_utf8(compressed.model_name, 16).ljust(16, b"\x00")

    header = struct.pack(
        "<4sB B 16s I I I B I B 4s",
        MAGIC,                          # 4 bytes
        FORMAT_VERSION,                 # 1 byte
        compressed.num_rvq_levels,      # 1 byte
        model_name_bytes,               # 16 bytes
        compressed.sample_rate,         # 4 bytes
        compressed.original_sample_rate,  # 4 bytes
        compressed.num_samples,         # 4 bytes
        compressed.channels,            # 1 byte
        duration_ms,                    # 4 bytes
        BITS_PER_TOKEN,                 # 1 byte
        b"\x00\x00\x00\x00",           # 4 bytes reserved
    )

    with open(path, "wb") as f:
        f.write(header)
        for codes in compressed.codes:
            arr = np.asarray(codes, dtype=np.uint16)
            f.write(struct.pack("<I", len(arr)))
            f.write(arr.tobytes())

    return path


def load_snac(path: Union[str, Path]) -> CompressedAudio:
    """Load a .snac file and return CompressedAudio."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SNAC file not found: {path}")

    with open(path, "rb") as f:
        header_data = f.read(HEADER_SIZE)
        if len(header_data) < HEADER_SIZE:
            raise ValueError("File too small to be a valid .snac file")

        (
            magic,
            version,
            num_levels,
            model_name_raw,
            sample_rate,
            original_sr,
            num_samples,
            channels,
            duration_ms,
            bits_per_token,
            _reserved,
        ) = struct.unpack("<4sB B 16s I I I B I B 4s", header_data)

        if magic != MAGIC:
            raise ValueError(
                f"Invalid .snac file: expected magic {MAGIC!r}, got {magic!r}"
            )
        if version > FORMAT_VERSION:
            raise ValueError(
                f"Unsupported .snac format version: {version} "
                f"(max supported: {FORMAT_VERSION})"
            )

        model_name = model_name_raw.rstrip(b"\x00").decode("utf-8")
        duration_seconds = duration_ms / 1000.0

        codes: List[np.ndarray] = []
        for _ in range(num_levels):
            count_data = f.read(4)
            if len(count_data) < 4:
                raise ValueError("Unexpected end of file reading token count")
            count = struct.unpack("<I", count_data)[0]
            token_data = f.read(count * 2)
            if len(token_data) < count * 2:
                raise ValueError("Unexpected end of file reading token data")
            arr = np.frombuffer(token_data, dtype=np.uint16).copy()
            codes.append(arr)

    return CompressedAudio(
        codes=codes,
        model_name=model_name,
        sample_rate=sample_rate,
        original_sample_rate=original_sr,
        num_samples=num_samples,
        channels=channels,
        duration_seconds=duration_seconds,
    )


def get_snac_info(path: Union[str, Path]) -> Dict[str, Any]:
    """Read only the header of a .snac file (no token data loaded)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SNAC file not found: {path}")

    file_size = path.stat().st_size

    with open(path, "rb") as f:
        header_data = f.read(HEADER_SIZE)
        if len(header_data) < HEADER_SIZE:
            raise ValueError("File too small to be a valid .snac file")

        (
            magic,
            version,
            num_levels,
            model_name_raw,
            sample_rate,
            original_sr,
            num_samples,
            channels,
            duration_ms,
            bits_per_token,
            _reserved,
        ) = struct.unpack("<4sB B 16s I I I B I B 4s", header_data)

        if magic != MAGIC:
            raise ValueError(f"Invalid .snac file: expected magic {MAGIC!r}")

        model_name = model_name_raw.rstrip(b"\x00").decode("utf-8")

        # Read token counts per level (without loading all token data)
        token_counts = []
        for _ in range(num_levels):
            count_data = f.read(4)
            if len(count_data) < 4:
                break
            count = struct.unpack("<I", count_data)[0]
            token_counts.append(count)
            f.seek(count * 2, 1)  # skip token data

    return {
        "model_name": model_name,
        "version": version,
        "num_rvq_levels": num_levels,
        "sample_rate": sample_rate,
        "original_sample_rate": original_sr,
        "num_samples": num_samples,
        "channels": channels,
        "duration_seconds": duration_ms / 1000.0,
        "bits_per_token": bits_per_token,
        "token_counts": token_counts,
        "total_tokens": sum(token_counts),
        "file_size_bytes": file_size,
    }
