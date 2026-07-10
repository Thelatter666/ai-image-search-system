"""
Tests for scripts/batch_import.py — batch image import & dedup logic.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def temp_image_dir(tmp_path: Path) -> Path:
    """Create a temporary directory with test images."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(seed=42)
    for i in range(5):
        arr = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
        path = img_dir / f"test_{i}.jpg"
        PILImage.fromarray(arr).save(str(path))
    return img_dir


@pytest.fixture()
def temp_storage(tmp_path: Path, monkeypatch) -> Path:
    """Mock STORAGE_DIR to use tmp_path."""
    from scripts import batch_import

    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    monkeypatch.setattr(batch_import, "STORAGE_DIR", storage_dir)
    return storage_dir


# ---------------------------------------------------------------------------
# File collection
# ---------------------------------------------------------------------------


class TestCollectImages:

    def test_collects_all_images(self, temp_image_dir: Path):
        """collect_images should find all supported image files."""
        from scripts.batch_import import collect_images

        images = collect_images(temp_image_dir)
        assert len(images) == 5
        for path in images:
            assert path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}

    def test_skips_unsupported_files(self, tmp_path: Path):
        """collect_images should skip non-image files."""
        from scripts.batch_import import collect_images

        (tmp_path / "doc.txt").write_text("hello")
        (tmp_path / "img.jpg").write_bytes(b"fake jpg")

        images = collect_images(tmp_path)
        assert len(images) == 1
        assert images[0].name == "img.jpg"

    def test_recursive(self, tmp_path: Path):
        """collect_images should scan recursively."""
        from scripts.batch_import import collect_images

        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "a.jpg").write_bytes(b"a")
        (sub / "b.jpg").write_bytes(b"b")

        images = collect_images(tmp_path)
        assert len(images) == 2

    def test_empty_dir(self, tmp_path: Path):
        """collect_images should return empty list for empty dir."""
        from scripts.batch_import import collect_images

        images = collect_images(tmp_path)
        assert images == []

    def test_sorted_output(self, tmp_path: Path):
        """collect_images should return sorted paths."""
        from scripts.batch_import import collect_images

        (tmp_path / "c.jpg").write_bytes(b"c")
        (tmp_path / "a.jpg").write_bytes(b"a")
        (tmp_path / "b.jpg").write_bytes(b"b")

        images = collect_images(tmp_path)
        names = [p.name for p in images]
        assert names == sorted(names)


# ---------------------------------------------------------------------------
# File fingerprint
# ---------------------------------------------------------------------------


class TestFileFingerprint:

    def test_returns_size_and_hash(self, tmp_path: Path):
        """file_fingerprint should return (size, hexdigest)."""
        from scripts.batch_import import file_fingerprint

        path = tmp_path / "test.bin"
        path.write_bytes(b"hello world")
        size, digest = file_fingerprint(path)
        assert size == 11
        assert len(digest) == 64
        assert digest == hashlib.sha256(b"hello world").hexdigest()

    def test_same_content_same_fingerprint(self, tmp_path: Path):
        """Identical files should have identical fingerprints."""
        from scripts.batch_import import file_fingerprint

        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        content = b"same content " * 100
        a.write_bytes(content)
        b.write_bytes(content)

        assert file_fingerprint(a) == file_fingerprint(b)

    def test_different_content_different_fingerprint(self, tmp_path: Path):
        """Different files should have different fingerprints."""
        from scripts.batch_import import file_fingerprint

        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"content one")
        b.write_bytes(b"content two")

        assert file_fingerprint(a) != file_fingerprint(b)

    def test_1k_boundary(self, tmp_path: Path):
        """Fingerprint only uses first 1KB."""
        from scripts.batch_import import file_fingerprint

        path = tmp_path / "large.bin"
        # Files differ after 1KB
        header = b"X" * 1024
        path.write_bytes(header + b"different suffix")
        size, digest = file_fingerprint(path)
        assert digest == hashlib.sha256(header).hexdigest()


# ---------------------------------------------------------------------------
# Supported extensions
# ---------------------------------------------------------------------------


class TestSupportedExtensions:

    def test_all_formats(self):
        """SUPPORTED_EXTENSIONS should contain all documented formats."""
        from scripts.batch_import import SUPPORTED_EXTENSIONS

        expected = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
        assert SUPPORTED_EXTENSIONS == expected


# ---------------------------------------------------------------------------
# Dry-run integration
# ---------------------------------------------------------------------------


class TestDryRun:

    def test_dry_run_exits_early(self, temp_image_dir: Path, monkeypatch):
        """--dry-run should exit early without touching the database."""
        import argparse
        from scripts import batch_import

        class FakeArgs:
            dir = temp_image_dir
            dry_run = True
            overwrite = False
            no_detection = False
            method = "both"
            verbose = False

        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda self: FakeArgs)

        # dry_run should sys.exit(0) after printing the file list
        with pytest.raises(SystemExit) as exc_info:
            batch_import.main()
        assert exc_info.value.code == 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:

    def test_nonexistent_dir(self, monkeypatch):
        """Passing a non-existent directory should sys.exit(1)."""
        from scripts import batch_import

        class FakeArgs:
            dir = Path("/nonexistent/path/12345")
            dry_run = False
            overwrite = False
            no_detection = False
            method = "both"
            verbose = False

        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda self: FakeArgs)

        with pytest.raises(SystemExit) as exc_info:
            batch_import.main()
        assert exc_info.value.code == 1

    def test_not_a_directory(self, tmp_path, monkeypatch):
        """Passing a file instead of directory should sys.exit(1)."""
        from scripts import batch_import

        file_path = tmp_path / "file.txt"
        file_path.write_text("hello")

        class FakeArgs:
            dir = file_path
            dry_run = False
            overwrite = False
            no_detection = False
            method = "both"
            verbose = False

        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda self: FakeArgs)

        with pytest.raises(SystemExit) as exc_info:
            batch_import.main()
        assert exc_info.value.code == 1

    def test_empty_dir_exits_early(self, tmp_path, monkeypatch):
        """An empty directory should exit with code 0."""
        from scripts import batch_import

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        class FakeArgs:
            dir = empty_dir
            dry_run = False
            overwrite = False
            no_detection = False
            method = "both"
            verbose = False

        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", lambda self: FakeArgs)

        with pytest.raises(SystemExit) as exc_info:
            batch_import.main()
        assert exc_info.value.code == 0
