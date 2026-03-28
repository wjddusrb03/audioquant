"""Data models for AudioQuant."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ModelInfo:
    """Metadata about a SNAC model variant."""

    name: str
    hub_id: str
    sample_rate: int
    bitrate_kbps: float
    num_rvq_levels: int
    token_rates: List[int]
    params_millions: float
    recommended_use: str
    downsampling_factor: int

    @property
    def total_tokens_per_second(self) -> int:
        return sum(self.token_rates)

    @property
    def compression_ratio_raw(self) -> float:
        """Compression ratio vs 16-bit PCM."""
        if self.bitrate_kbps <= 0:
            return 0.0
        raw_bitrate = self.sample_rate * 16  # bits per second
        return raw_bitrate / (self.bitrate_kbps * 1000)


@dataclass
class AudioFile:
    """Metadata about an input/output audio file."""

    path: Path
    sample_rate: int
    channels: int
    num_samples: int
    duration_seconds: float
    format: str
    bit_depth: Optional[int] = None
    file_size_bytes: int = 0

    @property
    def bitrate_kbps(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return (self.file_size_bytes * 8) / (self.duration_seconds * 1000)

    @property
    def is_stereo(self) -> bool:
        return self.channels > 1


@dataclass
class CompressedAudio:
    """Represents SNAC-compressed audio data."""

    codes: List[Any]
    model_name: str
    sample_rate: int
    original_sample_rate: int
    num_samples: int
    channels: int
    duration_seconds: float

    @property
    def total_tokens(self) -> int:
        return sum(len(c) for c in self.codes)

    @property
    def num_rvq_levels(self) -> int:
        return len(self.codes)


@dataclass
class CodecResult:
    """Result of an encode or decode operation."""

    input_file: AudioFile
    output_path: Path
    operation: str
    model_name: str
    elapsed_seconds: float
    input_size_bytes: int
    output_size_bytes: int
    device: str

    @property
    def compression_ratio(self) -> float:
        if self.operation == "compress":
            if self.output_size_bytes == 0:
                return 0.0
            return self.input_size_bytes / self.output_size_bytes
        else:
            if self.input_size_bytes == 0:
                return 0.0
            return self.output_size_bytes / self.input_size_bytes

    @property
    def speed_realtime(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.input_file.duration_seconds / self.elapsed_seconds


@dataclass
class BenchmarkResult:
    """Result of benchmarking a single model against a single audio file."""

    model_name: str
    audio_file: AudioFile
    encode_time: float
    decode_time: float
    compressed_size_bytes: int
    compression_ratio: float
    snr_db: Optional[float] = None
    pesq_score: Optional[float] = None
    spectral_distance: Optional[float] = None
    device: str = "cpu"


@dataclass
class StreamConfig:
    """Configuration for streaming encode/decode."""

    model_name: str = "snac_24khz"
    chunk_duration_seconds: float = 1.0
    overlap_seconds: float = 0.05
    device: str = "cpu"
    buffer_size: int = 4096


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODELS: Dict[str, ModelInfo] = {
    "snac_24khz": ModelInfo(
        name="snac_24khz",
        hub_id="hubertsiuzdak/snac_24khz",
        sample_rate=24000,
        bitrate_kbps=0.98,
        num_rvq_levels=3,
        token_rates=[12, 23, 47],
        params_millions=19.8,
        recommended_use="speech",
        downsampling_factor=512,
    ),
    "snac_32khz": ModelInfo(
        name="snac_32khz",
        hub_id="hubertsiuzdak/snac_32khz",
        sample_rate=32000,
        bitrate_kbps=1.9,
        num_rvq_levels=4,
        token_rates=[10, 21, 42, 83],
        params_millions=54.5,
        recommended_use="music",
        downsampling_factor=320,
    ),
    "snac_44khz": ModelInfo(
        name="snac_44khz",
        hub_id="hubertsiuzdak/snac_44khz",
        sample_rate=44100,
        bitrate_kbps=2.6,
        num_rvq_levels=4,
        token_rates=[14, 29, 57, 115],
        params_millions=54.5,
        recommended_use="music",
        downsampling_factor=384,
    ),
}


def get_model_for_use(use: str) -> ModelInfo:
    """Return the best model for a given use case ('speech' or 'music')."""
    for info in MODELS.values():
        if info.recommended_use == use:
            return info
    raise ValueError(f"Unknown use case: {use!r}. Choose 'speech' or 'music'.")
