"""Tests for audioquant.codec module — all SNAC/torch interactions are mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# We need torch for tensor creation in tests
import torch

from audioquant.models import MODELS, CompressedAudio, ModelInfo


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clear_codec_cache():
    """Ensure each test starts with a clean model cache."""
    from audioquant import codec
    codec._model_cache.clear()
    yield
    codec._model_cache.clear()


def _make_mock_snac_model():
    """Return a mock that behaves like a SNAC model."""
    model = MagicMock()
    model.eval.return_value = model
    model.to.return_value = model
    # encode returns a list of tensors (one per RVQ level)
    model.encode.return_value = [
        torch.randint(0, 4096, (1, 50)),
        torch.randint(0, 4096, (1, 100)),
        torch.randint(0, 4096, (1, 200)),
    ]
    # decode returns (1, 1, T) audio tensor
    model.decode.return_value = torch.randn(1, 1, 24000)
    return model


# ---------------------------------------------------------------------------
# detect_device
# ---------------------------------------------------------------------------

class TestDetectDevice:
    @patch("torch.cuda.is_available", return_value=True)
    def test_returns_cuda_when_available(self, _mock_cuda):
        from audioquant.codec import detect_device
        assert detect_device() == "cuda"

    @patch("torch.cuda.is_available", return_value=False)
    def test_returns_cpu_when_no_gpu(self, _mock_cuda):
        from audioquant.codec import detect_device
        # Also need to handle the mps check
        with patch("torch.backends.mps.is_available", return_value=False, create=True):
            assert detect_device() == "cpu"

    @patch("torch.cuda.is_available", return_value=False)
    def test_returns_mps_when_available(self, _mock_cuda):
        from audioquant.codec import detect_device
        mock_backends = MagicMock()
        mock_backends.mps.is_available.return_value = True
        with patch("torch.backends", mock_backends):
            assert detect_device() == "mps"


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------

class TestLoadModel:
    @patch("snac.SNAC.from_pretrained")
    def test_loads_model_and_returns_tuple(self, mock_from_pretrained):
        from audioquant.codec import load_model
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        model, device = load_model("snac_24khz", device="cpu")
        assert model is mock_model
        assert device == "cpu"
        mock_from_pretrained.assert_called_once_with("hubertsiuzdak/snac_24khz")

    @patch("snac.SNAC.from_pretrained")
    def test_caches_model(self, mock_from_pretrained):
        from audioquant.codec import load_model
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        m1, _ = load_model("snac_24khz", device="cpu")
        m2, _ = load_model("snac_24khz", device="cpu")
        assert m1 is m2
        # Only called once thanks to caching
        assert mock_from_pretrained.call_count == 1

    @patch("snac.SNAC.from_pretrained")
    def test_different_devices_not_shared(self, mock_from_pretrained):
        from audioquant.codec import load_model
        mock_from_pretrained.return_value = _make_mock_snac_model()

        load_model("snac_24khz", device="cpu")
        load_model("snac_24khz", device="cuda")
        assert mock_from_pretrained.call_count == 2

    def test_invalid_model_name_raises(self):
        from audioquant.codec import load_model
        with pytest.raises(ValueError, match="Unknown model"):
            load_model("nonexistent_model", device="cpu")

    @patch("snac.SNAC.from_pretrained")
    def test_loads_32khz(self, mock_from_pretrained):
        from audioquant.codec import load_model
        mock_from_pretrained.return_value = _make_mock_snac_model()
        model, device = load_model("snac_32khz", device="cpu")
        mock_from_pretrained.assert_called_once_with("hubertsiuzdak/snac_32khz")

    @patch("snac.SNAC.from_pretrained")
    def test_loads_44khz(self, mock_from_pretrained):
        from audioquant.codec import load_model
        mock_from_pretrained.return_value = _make_mock_snac_model()
        model, device = load_model("snac_44khz", device="cpu")
        mock_from_pretrained.assert_called_once_with("hubertsiuzdak/snac_44khz")


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------

class TestEncode:
    @patch("snac.SNAC.from_pretrained")
    def test_basic_encode(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        audio = torch.randn(1, 1, 24000)
        result = encode(audio, model_name="snac_24khz", device="cpu")
        assert isinstance(result, CompressedAudio)
        mock_model.encode.assert_called_once()

    @patch("snac.SNAC.from_pretrained")
    def test_encode_returns_correct_fields(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_from_pretrained.return_value = _make_mock_snac_model()

        audio = torch.randn(1, 1, 24000)
        result = encode(audio, model_name="snac_24khz", device="cpu",
                        original_sample_rate=44100, channels=2)
        assert result.model_name == "snac_24khz"
        assert result.sample_rate == 24000
        assert result.original_sample_rate == 44100
        assert result.num_samples == 24000
        assert result.channels == 2
        assert result.duration_seconds == pytest.approx(1.0)

    @patch("snac.SNAC.from_pretrained")
    def test_encode_codes_are_numpy_uint16(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_from_pretrained.return_value = _make_mock_snac_model()

        audio = torch.randn(1, 1, 24000)
        result = encode(audio, model_name="snac_24khz", device="cpu")
        for c in result.codes:
            assert isinstance(c, np.ndarray)
            assert c.dtype == np.uint16

    @patch("snac.SNAC.from_pretrained")
    def test_encode_1d_input(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_from_pretrained.return_value = _make_mock_snac_model()

        audio = torch.randn(24000)  # 1D
        result = encode(audio, model_name="snac_24khz", device="cpu")
        assert isinstance(result, CompressedAudio)

    @patch("snac.SNAC.from_pretrained")
    def test_encode_2d_input(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_from_pretrained.return_value = _make_mock_snac_model()

        audio = torch.randn(1, 24000)  # 2D
        result = encode(audio, model_name="snac_24khz", device="cpu")
        assert isinstance(result, CompressedAudio)

    @patch("snac.SNAC.from_pretrained")
    def test_encode_pads_audio(self, mock_from_pretrained):
        """Audio not divisible by downsampling factor should be padded."""
        from audioquant.codec import encode
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        # 24000 + 100 = 24100, not divisible by 512
        audio = torch.randn(1, 1, 24100)
        result = encode(audio, model_name="snac_24khz", device="cpu")
        # The encode should have been called with padded tensor
        called_tensor = mock_model.encode.call_args[0][0]
        assert called_tensor.shape[-1] % 512 == 0
        # But num_samples should reflect original
        assert result.num_samples == 24100

    @patch("snac.SNAC.from_pretrained")
    def test_encode_no_pad_when_divisible(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        # 512 * 47 = 24064 is divisible by 512
        audio = torch.randn(1, 1, 24064)
        encode(audio, model_name="snac_24khz", device="cpu")
        called_tensor = mock_model.encode.call_args[0][0]
        assert called_tensor.shape[-1] == 24064

    @patch("snac.SNAC.from_pretrained")
    def test_encode_default_original_sr(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_from_pretrained.return_value = _make_mock_snac_model()

        audio = torch.randn(1, 1, 24000)
        result = encode(audio, model_name="snac_24khz", device="cpu")
        # Without specifying original_sample_rate, it should default to model sr
        assert result.original_sample_rate == 24000

    @patch("snac.SNAC.from_pretrained")
    def test_encode_num_codes_matches_rvq_levels(self, mock_from_pretrained):
        from audioquant.codec import encode
        mock_from_pretrained.return_value = _make_mock_snac_model()

        audio = torch.randn(1, 1, 24000)
        result = encode(audio, model_name="snac_24khz", device="cpu")
        assert len(result.codes) == 3  # mock returns 3 levels


# ---------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------

class TestDecode:
    @patch("snac.SNAC.from_pretrained")
    def test_basic_decode(self, mock_from_pretrained):
        from audioquant.codec import decode
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        compressed = CompressedAudio(
            codes=[np.array([1, 2, 3], dtype=np.uint16) for _ in range(3)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=12000,
            channels=1,
            duration_seconds=0.5,
        )
        result = decode(compressed, device="cpu")
        assert result.shape == (1, 1, 12000)  # trimmed to num_samples
        mock_model.decode.assert_called_once()

    @patch("snac.SNAC.from_pretrained")
    def test_decode_trims_to_original_samples(self, mock_from_pretrained):
        from audioquant.codec import decode
        mock_model = _make_mock_snac_model()
        # decode returns more samples than needed (e.g. padded)
        mock_model.decode.return_value = torch.randn(1, 1, 30000)
        mock_from_pretrained.return_value = mock_model

        compressed = CompressedAudio(
            codes=[np.array([1, 2], dtype=np.uint16) for _ in range(3)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=20000,
            channels=1,
            duration_seconds=20000 / 24000,
        )
        result = decode(compressed, device="cpu")
        assert result.shape[-1] == 20000

    @patch("snac.SNAC.from_pretrained")
    def test_decode_converts_codes_to_int64(self, mock_from_pretrained):
        from audioquant.codec import decode
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        compressed = CompressedAudio(
            codes=[np.array([1, 2, 3], dtype=np.uint16) for _ in range(3)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=12000,
            channels=1,
            duration_seconds=0.5,
        )
        decode(compressed, device="cpu")
        # Verify codes passed to model.decode are tensors
        call_args = mock_model.decode.call_args[0][0]
        for t in call_args:
            assert t.dtype == torch.int64

    @patch("snac.SNAC.from_pretrained")
    def test_decode_returns_cpu_tensor(self, mock_from_pretrained):
        from audioquant.codec import decode
        mock_model = _make_mock_snac_model()
        mock_from_pretrained.return_value = mock_model

        compressed = CompressedAudio(
            codes=[np.array([1], dtype=np.uint16) for _ in range(3)],
            model_name="snac_24khz",
            sample_rate=24000,
            original_sample_rate=24000,
            num_samples=12000,
            channels=1,
            duration_seconds=0.5,
        )
        result = decode(compressed, device="cpu")
        assert result.device.type == "cpu"


# ---------------------------------------------------------------------------
# get_model_info
# ---------------------------------------------------------------------------

class TestGetModelInfo:
    def test_get_24khz(self):
        from audioquant.codec import get_model_info
        info = get_model_info("snac_24khz")
        assert isinstance(info, ModelInfo)
        assert info.sample_rate == 24000
        assert info.num_rvq_levels == 3

    def test_get_32khz(self):
        from audioquant.codec import get_model_info
        info = get_model_info("snac_32khz")
        assert info.sample_rate == 32000
        assert info.num_rvq_levels == 4

    def test_get_44khz(self):
        from audioquant.codec import get_model_info
        info = get_model_info("snac_44khz")
        assert info.sample_rate == 44100
        assert info.num_rvq_levels == 4

    def test_invalid_model_raises(self):
        from audioquant.codec import get_model_info
        with pytest.raises(ValueError, match="Unknown model"):
            get_model_info("bad_model")


# ---------------------------------------------------------------------------
# clear_cache
# ---------------------------------------------------------------------------

class TestClearCache:
    @patch("snac.SNAC.from_pretrained")
    def test_clear_cache_empties_dict(self, mock_from_pretrained):
        from audioquant.codec import clear_cache, load_model, _model_cache
        mock_from_pretrained.return_value = _make_mock_snac_model()

        load_model("snac_24khz", device="cpu")
        assert len(_model_cache) == 1
        clear_cache()
        assert len(_model_cache) == 0

    @patch("snac.SNAC.from_pretrained")
    def test_clear_cache_forces_reload(self, mock_from_pretrained):
        from audioquant.codec import clear_cache, load_model
        mock_from_pretrained.return_value = _make_mock_snac_model()

        load_model("snac_24khz", device="cpu")
        clear_cache()
        load_model("snac_24khz", device="cpu")
        assert mock_from_pretrained.call_count == 2
