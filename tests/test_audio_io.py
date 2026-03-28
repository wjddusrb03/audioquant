"""Tests for audioquant.audio_io module — all torchaudio interactions are mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import torch

from audioquant.audio_io import (
    _detect_format,
    get_audio_info,
    read_audio,
    resample,
    write_audio,
)
from audioquant.models import AudioFile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_torchaudio_info():
    """Return a mock torchaudio.info result."""
    info = MagicMock()
    info.sample_rate = 44100
    info.num_channels = 2
    info.num_frames = 88200
    info.bits_per_sample = 16
    return info


# ---------------------------------------------------------------------------
# read_audio
# ---------------------------------------------------------------------------

class TestReadAudio:
    @patch("torchaudio.load")
    def test_basic_read(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 16000), 16000)
        p = tmp_path / "test.wav"
        p.touch()

        audio, sr = read_audio(p)
        assert sr == 16000
        assert audio.ndim == 3
        assert audio.shape[0] == 1  # batch
        assert audio.shape[1] == 1  # mono

    @patch("torchaudio.load")
    def test_stereo_to_mono(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(2, 16000), 16000)
        p = tmp_path / "stereo.wav"
        p.touch()

        audio, sr = read_audio(p)
        assert audio.shape[1] == 1  # mixed to mono

    @patch("torchaudio.functional.resample")
    @patch("torchaudio.load")
    def test_resampling(self, mock_load, mock_resample, tmp_path):
        mock_load.return_value = (torch.randn(1, 16000), 16000)
        mock_resample.return_value = torch.randn(1, 24000)
        p = tmp_path / "test.wav"
        p.touch()

        audio, original_sr = read_audio(p, target_sample_rate=24000)
        mock_resample.assert_called_once()
        assert original_sr == 16000  # returns original sr, not resampled

    @patch("torchaudio.load")
    def test_no_resample_when_same_rate(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 16000), 16000)
        p = tmp_path / "test.wav"
        p.touch()

        with patch("torchaudio.functional.resample") as mock_resample:
            read_audio(p, target_sample_rate=16000)
            mock_resample.assert_not_called()

    @patch("torchaudio.load")
    def test_output_shape_is_1_1_T(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 8000), 8000)
        p = tmp_path / "test.wav"
        p.touch()

        audio, _ = read_audio(p)
        assert audio.shape == (1, 1, 8000)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError, match="Audio file not found"):
            read_audio("/nonexistent/path/audio.wav")

    def test_unsupported_format(self, tmp_path):
        p = tmp_path / "test.txt"
        p.touch()
        with pytest.raises(ValueError, match="Unsupported audio format"):
            read_audio(p)

    @patch("torchaudio.load")
    def test_reads_mp3(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 16000), 16000)
        p = tmp_path / "test.mp3"
        p.touch()
        audio, sr = read_audio(p)
        assert audio.ndim == 3

    @patch("torchaudio.load")
    def test_reads_flac(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 16000), 16000)
        p = tmp_path / "test.flac"
        p.touch()
        audio, sr = read_audio(p)
        assert audio.ndim == 3

    @patch("torchaudio.load")
    def test_reads_ogg(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 16000), 16000)
        p = tmp_path / "test.ogg"
        p.touch()
        audio, sr = read_audio(p)
        assert audio.ndim == 3

    @patch("torchaudio.load")
    def test_multichannel_to_mono(self, mock_load, tmp_path):
        """5.1 surround (6 channels) should be mixed to mono."""
        mock_load.return_value = (torch.randn(6, 16000), 16000)
        p = tmp_path / "surround.wav"
        p.touch()
        audio, _ = read_audio(p)
        assert audio.shape[1] == 1


# ---------------------------------------------------------------------------
# write_audio
# ---------------------------------------------------------------------------

class TestWriteAudio:
    @patch("torchaudio.save")
    def test_basic_write(self, mock_save, tmp_path):
        tensor = torch.randn(1, 1, 16000)
        p = tmp_path / "out.wav"
        result = write_audio(tensor, p, 16000)
        mock_save.assert_called_once()
        assert result == p

    @patch("torchaudio.save")
    def test_creates_parent_dirs(self, mock_save, tmp_path):
        tensor = torch.randn(1, 1, 16000)
        p = tmp_path / "subdir" / "deep" / "out.wav"
        write_audio(tensor, p, 16000)
        assert p.parent.exists()

    @patch("torchaudio.save")
    def test_3d_to_2d_squeeze(self, mock_save, tmp_path):
        tensor = torch.randn(1, 1, 16000)
        p = tmp_path / "out.wav"
        write_audio(tensor, p, 16000)
        saved_tensor = mock_save.call_args[0][1]
        assert saved_tensor.ndim == 2  # (1, T)

    @patch("torchaudio.save")
    def test_1d_to_2d_unsqueeze(self, mock_save, tmp_path):
        tensor = torch.randn(16000)
        p = tmp_path / "out.wav"
        write_audio(tensor, p, 16000)
        saved_tensor = mock_save.call_args[0][1]
        assert saved_tensor.ndim == 2

    @patch("torchaudio.save")
    def test_2d_passthrough(self, mock_save, tmp_path):
        tensor = torch.randn(1, 16000)
        p = tmp_path / "out.wav"
        write_audio(tensor, p, 16000)
        saved_tensor = mock_save.call_args[0][1]
        assert saved_tensor.ndim == 2

    @patch("torchaudio.functional.resample")
    @patch("torchaudio.save")
    def test_write_with_resample(self, mock_save, mock_resample, tmp_path):
        mock_resample.return_value = torch.randn(1, 24000)
        tensor = torch.randn(1, 1, 16000)
        p = tmp_path / "out.wav"
        write_audio(tensor, p, 16000, target_sample_rate=24000)
        mock_resample.assert_called_once()
        # save should use the target sample rate
        assert mock_save.call_args[0][2] == 24000

    @patch("torchaudio.save")
    def test_write_no_resample_same_rate(self, mock_save, tmp_path):
        tensor = torch.randn(1, 1, 16000)
        p = tmp_path / "out.wav"
        with patch("torchaudio.functional.resample") as mock_resample:
            write_audio(tensor, p, 16000, target_sample_rate=16000)
            mock_resample.assert_not_called()


# ---------------------------------------------------------------------------
# get_audio_info
# ---------------------------------------------------------------------------

class TestGetAudioInfo:
    @patch("torchaudio.load")
    def test_basic_info(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(2, 88200), 44100)
        p = tmp_path / "test.wav"
        p.write_bytes(b"\x00" * 100)

        result = get_audio_info(p)
        assert isinstance(result, AudioFile)
        assert result.sample_rate == 44100
        assert result.channels == 2
        assert result.num_samples == 88200
        assert result.duration_seconds == pytest.approx(2.0)
        assert result.format == "wav"
        assert result.file_size_bytes == 100

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError, match="Audio file not found"):
            get_audio_info("/nonexistent/audio.wav")

    @patch("torchaudio.load")
    def test_mp3_format(self, mock_load, tmp_path):
        mock_load.return_value = (torch.randn(1, 44100), 44100)
        p = tmp_path / "test.mp3"
        p.write_bytes(b"\x00" * 50)

        result = get_audio_info(p)
        assert result.format == "mp3"
        assert result.channels == 1


# ---------------------------------------------------------------------------
# resample
# ---------------------------------------------------------------------------

class TestResample:
    def test_noop_when_rates_equal(self):
        audio = torch.randn(1, 16000)
        result = resample(audio, 16000, 16000)
        assert torch.equal(result, audio)

    @patch("torchaudio.functional.resample")
    def test_calls_torchaudio_resample(self, mock_resample):
        audio = torch.randn(1, 16000)
        mock_resample.return_value = torch.randn(1, 24000)
        result = resample(audio, 16000, 24000)
        mock_resample.assert_called_once_with(audio, 16000, 24000)


# ---------------------------------------------------------------------------
# _detect_format
# ---------------------------------------------------------------------------

class TestDetectFormat:
    @pytest.mark.parametrize("ext,expected", [
        (".wav", "wav"),
        (".mp3", "mp3"),
        (".flac", "flac"),
        (".ogg", "ogg"),
        (".opus", "opus"),
    ])
    def test_supported_formats(self, ext, expected):
        assert _detect_format(Path(f"test{ext}")) == expected

    def test_unsupported_extension(self):
        with pytest.raises(ValueError, match="Unrecognized audio format"):
            _detect_format(Path("test.aac"))

    def test_case_insensitive(self):
        assert _detect_format(Path("test.WAV")) == "wav"
        assert _detect_format(Path("test.Mp3")) == "mp3"
