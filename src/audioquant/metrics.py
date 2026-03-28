"""Audio quality metrics — SNR, spectral distance, PESQ (optional)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _to_numpy(tensor: Any) -> np.ndarray:
    """Convert a torch tensor or numpy array to a flat numpy float32 array."""
    if hasattr(tensor, "numpy"):
        return tensor.detach().cpu().numpy().flatten().astype(np.float32)
    return np.asarray(tensor).flatten().astype(np.float32)


def _align_lengths(a: np.ndarray, b: np.ndarray) -> tuple:
    """Trim to the shorter of the two arrays."""
    min_len = min(len(a), len(b))
    return a[:min_len], b[:min_len]


def snr(original: Any, reconstructed: Any) -> float:
    """Signal-to-Noise Ratio in dB."""
    orig = _to_numpy(original)
    recon = _to_numpy(reconstructed)
    orig, recon = _align_lengths(orig, recon)

    noise = orig - recon
    signal_power = np.sum(orig**2)
    noise_power = np.sum(noise**2)

    if noise_power < 1e-10:
        return float("inf")
    if signal_power < 1e-10:
        return float("-inf")
    return float(10 * np.log10(signal_power / noise_power))


def si_snr(original: Any, reconstructed: Any) -> float:
    """Scale-Invariant Signal-to-Noise Ratio in dB."""
    orig = _to_numpy(original)
    recon = _to_numpy(reconstructed)
    orig, recon = _align_lengths(orig, recon)

    # Zero-mean
    orig = orig - np.mean(orig)
    recon = recon - np.mean(recon)

    # s_target = <recon, orig> / ||orig||^2 * orig
    dot = np.sum(recon * orig)
    s_orig = np.sum(orig**2)
    if s_orig < 1e-10:
        return float("-inf")

    s_target = (dot / s_orig) * orig
    e_noise = recon - s_target

    target_power = np.sum(s_target**2)
    noise_power = np.sum(e_noise**2)

    if noise_power < 1e-10:
        return float("inf")
    return float(10 * np.log10(target_power / noise_power))


def spectral_distance(
    original: Any,
    reconstructed: Any,
    sample_rate: int,
    n_fft_sizes: Optional[list] = None,
) -> float:
    """Multi-resolution STFT distance (L1 of log-magnitude spectrograms)."""
    orig = _to_numpy(original)
    recon = _to_numpy(reconstructed)
    orig, recon = _align_lengths(orig, recon)

    if sample_rate <= 0:
        return 0.0

    if n_fft_sizes is None:
        n_fft_sizes = [512, 1024, 2048]

    distances = []
    for n_fft in n_fft_sizes:
        hop = n_fft // 4
        # Compute STFT using numpy
        orig_stft = _stft_magnitude(orig, n_fft, hop)
        recon_stft = _stft_magnitude(recon, n_fft, hop)

        # Log magnitude
        orig_log = np.log1p(orig_stft)
        recon_log = np.log1p(recon_stft)

        # L1 distance
        dist = np.mean(np.abs(orig_log - recon_log))
        distances.append(float(dist))

    return float(np.mean(distances))


def _stft_magnitude(signal: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Compute STFT magnitude using numpy."""
    # Pad signal
    pad_len = n_fft // 2
    padded = np.pad(signal, (pad_len, pad_len), mode="reflect")

    # Frame the signal
    num_frames = 1 + (len(padded) - n_fft) // hop_length
    if num_frames <= 0:
        return np.zeros((n_fft // 2 + 1, 1))

    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, n_fft),
        strides=(padded.strides[0] * hop_length, padded.strides[0]),
    ).copy()

    # Apply Hann window
    window = np.hanning(n_fft)
    frames *= window

    # FFT
    spectrum = np.fft.rfft(frames, n=n_fft, axis=-1)
    return np.abs(spectrum).T  # (freq_bins, time_frames)


def pesq_score(
    original: Any,
    reconstructed: Any,
    sample_rate: int,
) -> Optional[float]:
    """PESQ score (requires optional 'pesq' package).

    Returns None if pesq is not installed.
    Valid for 8000 or 16000 Hz — resamples internally if needed.
    """
    if sample_rate <= 0:
        return None

    try:
        from pesq import pesq as pesq_fn
    except ImportError:
        return None

    orig = _to_numpy(original)
    recon = _to_numpy(reconstructed)
    orig, recon = _align_lengths(orig, recon)

    # PESQ only supports 8000 or 16000
    target_rate = 16000
    if sample_rate not in (8000, 16000):
        try:
            import torchaudio
            import torch

            orig_t = torch.from_numpy(orig).unsqueeze(0)
            recon_t = torch.from_numpy(recon).unsqueeze(0)
            orig_t = torchaudio.functional.resample(orig_t, sample_rate, target_rate)
            recon_t = torchaudio.functional.resample(
                recon_t, sample_rate, target_rate
            )
            orig = orig_t.squeeze(0).numpy()
            recon = recon_t.squeeze(0).numpy()
            sample_rate = target_rate
        except Exception:
            return None

    try:
        mode = "wb" if sample_rate == 16000 else "nb"
        score = pesq_fn(sample_rate, orig, recon, mode)
        return float(score)
    except Exception:
        return None


def compression_ratio(original_size_bytes: int, compressed_size_bytes: int) -> float:
    """Compute compression ratio."""
    if compressed_size_bytes == 0:
        return 0.0
    return original_size_bytes / compressed_size_bytes


def compute_all_metrics(
    original: Any,
    reconstructed: Any,
    sample_rate: int,
    original_size: int,
    compressed_size: int,
) -> Dict[str, Optional[float]]:
    """Run all available metrics and return a dict."""
    return {
        "snr_db": snr(original, reconstructed),
        "si_snr_db": si_snr(original, reconstructed),
        "spectral_distance": spectral_distance(original, reconstructed, sample_rate),
        "pesq": pesq_score(original, reconstructed, sample_rate),
        "compression_ratio": compression_ratio(original_size, compressed_size),
    }
