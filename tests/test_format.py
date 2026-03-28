"""Tests for audioquant.format — .snac binary file save/load."""

import struct
from pathlib import Path

import numpy as np
import pytest

from audioquant.format import (
    FORMAT_VERSION,
    HEADER_SIZE,
    MAGIC,
    get_snac_info,
    load_snac,
    save_snac,
)
from audioquant.models import CompressedAudio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_compressed(
    num_levels=3,
    tokens_per_level=100,
    model_name="snac_24khz",
    sample_rate=24000,
    original_sample_rate=44100,
    num_samples=24000,
    channels=1,
    duration_seconds=1.0,
    max_token_value=4095,
):
    """Build a CompressedAudio with random codes."""
    rng = np.random.RandomState(42)
    codes = [
        rng.randint(0, max_token_value + 1, size=tokens_per_level, dtype=np.uint16)
        for _ in range(num_levels)
    ]
    return CompressedAudio(
        codes=codes,
        model_name=model_name,
        sample_rate=sample_rate,
        original_sample_rate=original_sample_rate,
        num_samples=num_samples,
        channels=channels,
        duration_seconds=duration_seconds,
    )


# ---------------------------------------------------------------------------
# Basic roundtrip
# ---------------------------------------------------------------------------

class TestRoundtrip:
    def test_roundtrip_3_levels(self, tmp_path):
        original = _make_compressed(num_levels=3, tokens_per_level=50)
        p = tmp_path / "test.snac"
        save_snac(original, p)
        loaded = load_snac(p)

        assert loaded.model_name == original.model_name
        assert loaded.sample_rate == original.sample_rate
        assert loaded.original_sample_rate == original.original_sample_rate
        assert loaded.num_samples == original.num_samples
        assert loaded.channels == original.channels
        assert abs(loaded.duration_seconds - original.duration_seconds) < 0.002
        assert loaded.num_rvq_levels == 3
        for orig_c, load_c in zip(original.codes, loaded.codes):
            np.testing.assert_array_equal(np.asarray(orig_c), np.asarray(load_c))

    def test_roundtrip_4_levels(self, tmp_path):
        original = _make_compressed(
            num_levels=4, tokens_per_level=80,
            model_name="snac_44khz", sample_rate=44100,
        )
        p = tmp_path / "test.snac"
        save_snac(original, p)
        loaded = load_snac(p)

        assert loaded.num_rvq_levels == 4
        assert loaded.model_name == "snac_44khz"
        assert loaded.sample_rate == 44100
        for orig_c, load_c in zip(original.codes, loaded.codes):
            np.testing.assert_array_equal(np.asarray(orig_c), np.asarray(load_c))

    def test_roundtrip_various_token_counts(self, tmp_path):
        """Different number of tokens per level."""
        codes = [
            np.array([10, 20, 30], dtype=np.uint16),
            np.array([100, 200, 300, 400, 500], dtype=np.uint16),
            np.array([1000], dtype=np.uint16),
        ]
        ca = CompressedAudio(
            codes=codes, model_name="snac_24khz", sample_rate=24000,
            original_sample_rate=48000, num_samples=24000,
            channels=1, duration_seconds=1.0,
        )
        p = tmp_path / "varied.snac"
        save_snac(ca, p)
        loaded = load_snac(p)

        assert len(loaded.codes[0]) == 3
        assert len(loaded.codes[1]) == 5
        assert len(loaded.codes[2]) == 1
        np.testing.assert_array_equal(loaded.codes[0], codes[0])
        np.testing.assert_array_equal(loaded.codes[1], codes[1])
        np.testing.assert_array_equal(loaded.codes[2], codes[2])

    def test_multiple_save_load_cycles(self, tmp_path):
        original = _make_compressed(num_levels=3, tokens_per_level=20)
        for i in range(3):
            p = tmp_path / f"cycle_{i}.snac"
            save_snac(original, p)
            loaded = load_snac(p)
            for orig_c, load_c in zip(original.codes, loaded.codes):
                np.testing.assert_array_equal(np.asarray(orig_c), np.asarray(load_c))
            original = loaded  # re-save what was loaded


# ---------------------------------------------------------------------------
# Header verification
# ---------------------------------------------------------------------------

class TestHeader:
    def test_magic_bytes(self, tmp_path):
        ca = _make_compressed()
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        with open(p, "rb") as f:
            assert f.read(4) == MAGIC

    def test_version(self, tmp_path):
        ca = _make_compressed()
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        with open(p, "rb") as f:
            f.seek(4)
            assert struct.unpack("B", f.read(1))[0] == FORMAT_VERSION

    def test_model_name_in_header(self, tmp_path):
        ca = _make_compressed(model_name="snac_32khz")
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        with open(p, "rb") as f:
            f.seek(6)
            raw = f.read(16)
            name = raw.rstrip(b"\x00").decode("utf-8")
            assert name == "snac_32khz"

    def test_sample_rates_in_header(self, tmp_path):
        ca = _make_compressed(sample_rate=32000, original_sample_rate=48000)
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        with open(p, "rb") as f:
            f.seek(22)
            sr = struct.unpack("<I", f.read(4))[0]
            osr = struct.unpack("<I", f.read(4))[0]
            assert sr == 32000
            assert osr == 48000

    def test_channels_in_header(self, tmp_path):
        ca = _make_compressed(channels=2)
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        with open(p, "rb") as f:
            f.seek(34)
            ch = struct.unpack("B", f.read(1))[0]
            assert ch == 2

    def test_duration_in_header(self, tmp_path):
        ca = _make_compressed(duration_seconds=3.456)
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        with open(p, "rb") as f:
            f.seek(35)
            dur_ms = struct.unpack("<I", f.read(4))[0]
            assert dur_ms == 3456

    def test_header_size(self, tmp_path):
        ca = _make_compressed(num_levels=3, tokens_per_level=10)
        p = tmp_path / "test.snac"
        save_snac(ca, p)
        assert p.stat().st_size == HEADER_SIZE + 3 * (4 + 10 * 2)


# ---------------------------------------------------------------------------
# get_snac_info
# ---------------------------------------------------------------------------

class TestGetSnacInfo:
    def test_reads_header_fields(self, tmp_path):
        ca = _make_compressed(
            num_levels=3, tokens_per_level=50,
            model_name="snac_24khz", sample_rate=24000,
            original_sample_rate=44100, num_samples=24000,
            channels=1, duration_seconds=2.5,
        )
        p = tmp_path / "info.snac"
        save_snac(ca, p)
        info = get_snac_info(p)

        assert info["model_name"] == "snac_24khz"
        assert info["version"] == FORMAT_VERSION
        assert info["num_rvq_levels"] == 3
        assert info["sample_rate"] == 24000
        assert info["original_sample_rate"] == 44100
        assert info["num_samples"] == 24000
        assert info["channels"] == 1
        assert abs(info["duration_seconds"] - 2.5) < 0.002
        assert info["token_counts"] == [50, 50, 50]
        assert info["total_tokens"] == 150
        assert info["file_size_bytes"] == p.stat().st_size

    def test_info_nonexistent_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            get_snac_info(tmp_path / "nope.snac")


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrors:
    def test_load_nonexistent(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_snac(tmp_path / "nonexistent.snac")

    def test_load_wrong_magic(self, tmp_path):
        p = tmp_path / "bad_magic.snac"
        p.write_bytes(b"XXXX" + b"\x00" * 40)
        with pytest.raises(ValueError, match="Invalid .snac file"):
            load_snac(p)

    def test_load_truncated_file(self, tmp_path):
        p = tmp_path / "truncated.snac"
        p.write_bytes(b"SNAC\x01")  # only 5 bytes
        with pytest.raises(ValueError, match="too small"):
            load_snac(p)

    def test_load_empty_file(self, tmp_path):
        p = tmp_path / "empty.snac"
        p.write_bytes(b"")
        with pytest.raises(ValueError, match="too small"):
            load_snac(p)

    def test_load_unsupported_version(self, tmp_path):
        """Create a file with version 99."""
        ca = _make_compressed()
        p = tmp_path / "v99.snac"
        save_snac(ca, p)
        data = bytearray(p.read_bytes())
        data[4] = 99  # patch version byte
        p.write_bytes(bytes(data))
        with pytest.raises(ValueError, match="Unsupported .snac format version"):
            load_snac(p)

    def test_load_truncated_token_count(self, tmp_path):
        """Header says 3 levels but file ends after header."""
        ca = _make_compressed(num_levels=3, tokens_per_level=10)
        p = tmp_path / "trunc_tokens.snac"
        save_snac(ca, p)
        # Truncate to just past header
        data = p.read_bytes()[:HEADER_SIZE + 2]
        p.write_bytes(data)
        with pytest.raises(ValueError, match="Unexpected end of file"):
            load_snac(p)

    def test_load_truncated_token_data(self, tmp_path):
        """Token count says 100 but only partial data present."""
        ca = _make_compressed(num_levels=1, tokens_per_level=100)
        p = tmp_path / "trunc_data.snac"
        save_snac(ca, p)
        # Keep header + count (4 bytes) + partial token data (10 bytes instead of 200)
        data = p.read_bytes()[:HEADER_SIZE + 4 + 10]
        p.write_bytes(data)
        with pytest.raises(ValueError, match="Unexpected end of file"):
            load_snac(p)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

class TestPaths:
    def test_path_with_spaces(self, tmp_path):
        d = tmp_path / "path with spaces"
        d.mkdir()
        p = d / "test file.snac"
        ca = _make_compressed()
        save_snac(ca, p)
        loaded = load_snac(p)
        assert loaded.model_name == ca.model_name

    def test_unicode_path(self, tmp_path):
        d = tmp_path / "유니코드_경로"
        d.mkdir()
        p = d / "테스트.snac"
        ca = _make_compressed()
        save_snac(ca, p)
        loaded = load_snac(p)
        assert loaded.model_name == ca.model_name

    def test_save_creates_parent_dirs(self, tmp_path):
        p = tmp_path / "a" / "b" / "c" / "test.snac"
        ca = _make_compressed()
        save_snac(ca, p)
        assert p.exists()

    def test_string_path(self, tmp_path):
        ca = _make_compressed()
        p = str(tmp_path / "string_path.snac")
        save_snac(ca, p)
        loaded = load_snac(p)
        assert loaded.model_name == ca.model_name


# ---------------------------------------------------------------------------
# Token values / edge cases
# ---------------------------------------------------------------------------

class TestTokenValues:
    def test_token_values_preserved_exactly(self, tmp_path):
        codes = [np.array([0, 1, 4095, 2048, 65535], dtype=np.uint16)]
        ca = CompressedAudio(
            codes=codes, model_name="snac_24khz", sample_rate=24000,
            original_sample_rate=44100, num_samples=24000,
            channels=1, duration_seconds=1.0,
        )
        p = tmp_path / "exact.snac"
        save_snac(ca, p)
        loaded = load_snac(p)
        np.testing.assert_array_equal(loaded.codes[0], codes[0])

    def test_large_token_arrays(self, tmp_path):
        rng = np.random.RandomState(99)
        codes = [rng.randint(0, 4096, size=10000, dtype=np.uint16) for _ in range(3)]
        ca = CompressedAudio(
            codes=codes, model_name="snac_24khz", sample_rate=24000,
            original_sample_rate=44100, num_samples=240000,
            channels=1, duration_seconds=10.0,
        )
        p = tmp_path / "large.snac"
        save_snac(ca, p)
        loaded = load_snac(p)

        assert loaded.total_tokens == 30000
        for orig_c, load_c in zip(codes, loaded.codes):
            np.testing.assert_array_equal(orig_c, load_c)

    def test_empty_token_levels(self, tmp_path):
        codes = [
            np.array([], dtype=np.uint16),
            np.array([], dtype=np.uint16),
            np.array([], dtype=np.uint16),
        ]
        ca = CompressedAudio(
            codes=codes, model_name="snac_24khz", sample_rate=24000,
            original_sample_rate=44100, num_samples=0,
            channels=1, duration_seconds=0.0,
        )
        p = tmp_path / "empty.snac"
        save_snac(ca, p)
        loaded = load_snac(p)
        assert loaded.total_tokens == 0
        for c in loaded.codes:
            assert len(c) == 0

    def test_zero_duration(self, tmp_path):
        ca = _make_compressed(duration_seconds=0.0)
        p = tmp_path / "zerodur.snac"
        save_snac(ca, p)
        loaded = load_snac(p)
        assert loaded.duration_seconds == 0.0

    def test_model_name_truncated_at_16(self, tmp_path):
        long_name = "a" * 30
        ca = _make_compressed(model_name=long_name)
        p = tmp_path / "longname.snac"
        save_snac(ca, p)
        loaded = load_snac(p)
        assert loaded.model_name == long_name[:16]
