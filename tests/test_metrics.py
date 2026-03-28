"""Tests for audioquant.metrics — audio quality metrics."""

import math
from unittest.mock import patch

import numpy as np
import pytest

from audioquant.metrics import (
    _align_lengths,
    _to_numpy,
    compression_ratio,
    compute_all_metrics,
    pesq_score,
    si_snr,
    snr,
    spectral_distance,
)


# ---------------------------------------------------------------------------
# _to_numpy
# ---------------------------------------------------------------------------

class TestToNumpy:
    def test_numpy_array(self):
        a = np.array([1.0, 2.0, 3.0])
        result = _to_numpy(a)
        assert result.dtype == np.float32
        np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])

    def test_numpy_2d_flattened(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = _to_numpy(a)
        assert result.ndim == 1
        assert len(result) == 4

    def test_python_list(self):
        result = _to_numpy([1.0, 2.0, 3.0])
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32

    def test_torch_tensor(self):
        """Test with torch tensor if available, skip otherwise."""
        try:
            import torch
        except ImportError:
            pytest.skip("torch not installed")
        t = torch.tensor([1.0, 2.0, 3.0])
        result = _to_numpy(t)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])

    def test_torch_tensor_2d(self):
        try:
            import torch
        except ImportError:
            pytest.skip("torch not installed")
        t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        result = _to_numpy(t)
        assert result.ndim == 1
        assert len(result) == 4


# ---------------------------------------------------------------------------
# _align_lengths
# ---------------------------------------------------------------------------

class TestAlignLengths:
    def test_same_length(self):
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        ra, rb = _align_lengths(a, b)
        assert len(ra) == 3
        assert len(rb) == 3

    def test_first_longer(self):
        a = np.array([1, 2, 3, 4, 5])
        b = np.array([10, 20])
        ra, rb = _align_lengths(a, b)
        assert len(ra) == 2
        assert len(rb) == 2
        np.testing.assert_array_equal(ra, [1, 2])

    def test_second_longer(self):
        a = np.array([1])
        b = np.array([10, 20, 30])
        ra, rb = _align_lengths(a, b)
        assert len(ra) == 1
        assert len(rb) == 1


# ---------------------------------------------------------------------------
# snr
# ---------------------------------------------------------------------------

class TestSNR:
    def test_identical_signals_inf(self):
        sig = np.random.randn(1000).astype(np.float32)
        result = snr(sig, sig)
        assert result == float("inf")

    def test_known_noise_level(self):
        rng = np.random.RandomState(42)
        sig = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
        noise = rng.randn(16000).astype(np.float32) * 0.01
        recon = sig + noise
        result = snr(sig, recon)
        # Signal power much larger than noise power => high SNR
        assert result > 20.0

    def test_different_length_trimming(self):
        sig = np.ones(100, dtype=np.float32)
        recon = np.ones(80, dtype=np.float32) * 1.01
        result = snr(sig, recon)
        # Should not raise, should use 80 samples
        assert isinstance(result, float)
        assert result > 0

    def test_zero_signal(self):
        sig = np.zeros(100, dtype=np.float32)
        recon = np.zeros(100, dtype=np.float32)
        # Both zero => noise_power ~0 => inf
        result = snr(sig, recon)
        assert result == float("inf")

    def test_single_sample(self):
        result = snr(np.array([1.0]), np.array([1.0]))
        assert result == float("inf")


# ---------------------------------------------------------------------------
# si_snr
# ---------------------------------------------------------------------------

class TestSISNR:
    def test_identical_signals(self):
        sig = np.random.randn(1000).astype(np.float32)
        result = si_snr(sig, sig)
        assert result == float("inf")

    def test_scaled_signals(self):
        """SI-SNR should be high for scaled version of the same signal."""
        rng = np.random.RandomState(7)
        sig = rng.randn(4000).astype(np.float32)
        scaled = sig * 2.0
        result = si_snr(sig, scaled)
        assert result > 50.0  # nearly perfect modulo scale

    def test_orthogonal_signals(self):
        """If reconstructed is orthogonal to original, SI-SNR should be very low."""
        # Use signals that are already zero-mean and orthogonal
        orig = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        recon = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
        # dot product is 0, so s_target=0 and SI-SNR = -inf
        result = si_snr(orig, recon)
        assert result == float("-inf")

    def test_zero_original_neg_inf(self):
        sig = np.zeros(100, dtype=np.float32)
        recon = np.ones(100, dtype=np.float32)
        result = si_snr(sig, recon)
        assert result == float("-inf")

    def test_single_sample_constant(self):
        # After zero-mean, single constant becomes 0 => -inf
        result = si_snr(np.array([5.0]), np.array([5.0]))
        assert result == float("-inf")


# ---------------------------------------------------------------------------
# spectral_distance
# ---------------------------------------------------------------------------

class TestSpectralDistance:
    def test_identical_signals_zero(self):
        sig = np.sin(2 * np.pi * 440 * np.arange(8000) / 16000).astype(np.float32)
        result = spectral_distance(sig, sig, sample_rate=16000)
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_different_signals_positive(self):
        rng = np.random.RandomState(123)
        sig1 = rng.randn(8000).astype(np.float32)
        sig2 = rng.randn(8000).astype(np.float32)
        result = spectral_distance(sig1, sig2, sample_rate=16000)
        assert result > 0.0

    def test_custom_fft_sizes(self):
        sig = np.sin(2 * np.pi * 440 * np.arange(4000) / 16000).astype(np.float32)
        result = spectral_distance(sig, sig, sample_rate=16000, n_fft_sizes=[256, 512])
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_short_signal(self):
        """Signal shorter than some FFT sizes should still work."""
        sig = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        recon = np.array([0.1, 0.2, 0.3, 0.5], dtype=np.float32)
        result = spectral_distance(sig, recon, sample_rate=16000)
        assert isinstance(result, float)

    def test_single_sample_signal(self):
        sig = np.array([1.0], dtype=np.float32)
        result = spectral_distance(sig, sig, sample_rate=16000)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# compression_ratio
# ---------------------------------------------------------------------------

class TestCompressionRatio:
    def test_basic(self):
        assert compression_ratio(100000, 5000) == pytest.approx(20.0)

    def test_no_compression(self):
        assert compression_ratio(1000, 1000) == pytest.approx(1.0)

    def test_zero_compressed(self):
        assert compression_ratio(1000, 0) == 0.0

    def test_larger_compressed(self):
        result = compression_ratio(100, 200)
        assert result == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# compute_all_metrics
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        sig = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
        result = compute_all_metrics(sig, sig, 16000, 100000, 5000)
        assert "snr_db" in result
        assert "si_snr_db" in result
        assert "spectral_distance" in result
        assert "pesq" in result
        assert "compression_ratio" in result

    def test_values_for_identical(self):
        sig = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
        result = compute_all_metrics(sig, sig, 16000, 100000, 5000)
        assert result["snr_db"] == float("inf")
        assert result["spectral_distance"] == pytest.approx(0.0, abs=1e-6)
        assert result["compression_ratio"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# pesq_score
# ---------------------------------------------------------------------------

class TestPesqScore:
    def test_returns_none_when_not_installed(self):
        """Mock import to ensure None is returned when pesq is absent."""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "pesq":
                raise ImportError("no pesq")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            sig = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
            result = pesq_score(sig, sig, 16000)
            assert result is None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_snr_empty_arrays(self):
        a = np.array([], dtype=np.float32)
        b = np.array([], dtype=np.float32)
        # sum of empty => 0, noise_power < 1e-10 => inf
        result = snr(a, b)
        assert result == float("inf")

    def test_si_snr_empty_arrays(self):
        a = np.array([], dtype=np.float32)
        b = np.array([], dtype=np.float32)
        result = si_snr(a, b)
        # mean of empty is nan, s_orig ~0 => -inf
        assert result == float("-inf")

    def test_very_long_arrays(self):
        rng = np.random.RandomState(0)
        sig = rng.randn(100000).astype(np.float32)
        noise = rng.randn(100000).astype(np.float32) * 0.001
        recon = sig + noise
        result = snr(sig, recon)
        assert result > 40.0

    def test_compression_ratio_zero_both(self):
        assert compression_ratio(0, 0) == 0.0

    def test_spectral_distance_different_lengths(self):
        sig1 = np.random.randn(8000).astype(np.float32)
        sig2 = np.random.randn(6000).astype(np.float32)
        result = spectral_distance(sig1, sig2, sample_rate=16000)
        assert isinstance(result, float)
        assert result >= 0.0
