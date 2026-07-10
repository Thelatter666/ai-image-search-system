"""
Tests for core.ml_engine.MLEngine — traditional ML feature extraction.

Uses randomly-generated images saved to ``tmp_path`` so that the full
I/O → extraction → comparison pipeline is exercised.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from core.ml_engine import MLEngine
from PIL import Image

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def engine() -> MLEngine:
    """Default MLEngine with standard parameters."""
    return MLEngine()


@pytest.fixture()
def random_images(tmp_path: Path) -> list[Path]:
    """Generate 4 deterministic random images and return their paths."""
    rng = np.random.default_rng(seed=42)
    paths: list[Path] = []
    for i in range(4):
        arr = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
        path = tmp_path / f"random_{i}.png"
        Image.fromarray(arr).save(str(path))
        paths.append(path)
    return paths


@pytest.fixture()
def solid_images(tmp_path: Path) -> list[Path]:
    """Generate solid-colour images for predictable histogram tests."""
    colours = {
        "red":   (255, 0, 0),
        "green": (0, 255, 0),
        "blue":  (0, 0, 255),
        "white": (255, 255, 255),
    }
    paths: list[Path] = []
    for name, rgb in colours.items():
        arr = np.full((100, 100, 3), rgb, dtype=np.uint8)
        path = tmp_path / f"solid_{name}.png"
        Image.fromarray(arr).save(str(path))
        paths.append(path)
    return paths


# ===================================================================
# 1. Colour histogram
# ===================================================================

class TestColorHistogram:

    def test_output_shape_default_bins(self, engine: MLEngine, random_images):
        """Default bins (30, 32, 32) → vector length = 94."""
        vec = engine.extract_color_histogram(random_images[0])
        assert vec.ndim == 1
        assert vec.shape[0] == 30 + 32 + 32  # 94

    def test_output_shape_custom_bins(self, engine: MLEngine, random_images):
        """Custom bins should produce the expected length."""
        vec = engine.extract_color_histogram(random_images[0], bins=(16, 16, 16))
        assert vec.shape[0] == 48

    def test_l2_normalized(self, engine: MLEngine, random_images):
        """Returned vector should have unit L2 norm."""
        vec = engine.extract_color_histogram(random_images[0])
        assert pytest.approx(np.linalg.norm(vec), abs=1e-6) == 1.0

    def test_unnormalized(self, engine: MLEngine, random_images):
        """With normalize=False the norm is *not* forced to 1."""
        vec = engine.extract_color_histogram(random_images[0], normalize=False)
        # Should be non-negative (histogram counts)
        assert np.all(vec >= 0)
        # Each channel histogram sums to pixel count → total = 3 × pixels
        total_pixels = 200 * 300
        assert pytest.approx(vec.sum(), rel=0.01) == total_pixels * 3

    def test_deterministic(self, engine: MLEngine, random_images):
        """Same image → same vector every time."""
        v1 = engine.extract_color_histogram(random_images[0])
        v2 = engine.extract_color_histogram(random_images[0])
        np.testing.assert_array_almost_equal(v1, v2)

    def test_different_images_differ(self, engine: MLEngine, random_images):
        """Two different random images should yield different histograms."""
        v1 = engine.extract_color_histogram(random_images[0])
        v2 = engine.extract_color_histogram(random_images[1])
        assert not np.allclose(v1, v2)

    def test_similar_colours_similar_histogram(
        self, engine: MLEngine, solid_images
    ):
        """
        Solid red vs solid green should have lower cosine similarity
        than solid red vs solid red.
        """
        v_red   = engine.extract_color_histogram(solid_images[0])
        v_green = engine.extract_color_histogram(solid_images[1])
        v_red2  = engine.extract_color_histogram(solid_images[0])

        sim_same  = engine.calculate_similarity(v_red, v_red2)
        sim_diff  = engine.calculate_similarity(v_red, v_green)
        assert sim_same > sim_diff

    def test_nonexistent_file_raises(self, engine: MLEngine, tmp_path):
        fake = tmp_path / "does_not_exist.jpg"
        with pytest.raises(FileNotFoundError):
            engine.extract_color_histogram(fake)

    def test_batch(self, engine: MLEngine, random_images):
        """Batch extraction returns (N, dim)."""
        batch = engine.extract_color_histogram_batch(random_images)
        assert batch.shape == (len(random_images), 94)


# ===================================================================
# 2. HOG
# ===================================================================

class TestHOG:

    def test_returns_1d_vector(self, engine: MLEngine, random_images):
        vec = engine.extract_hog(random_images[0])
        assert vec.ndim == 1
        assert vec.shape[0] > 0

    def test_l2_normalized(self, engine: MLEngine, random_images):
        vec = engine.extract_hog(random_images[0])
        assert pytest.approx(np.linalg.norm(vec), abs=1e-6) == 1.0

    def test_deterministic(self, engine: MLEngine, random_images):
        v1 = engine.extract_hog(random_images[0])
        v2 = engine.extract_hog(random_images[0])
        np.testing.assert_array_almost_equal(v1, v2)

    def test_different_images_differ(self, engine: MLEngine, random_images):
        v1 = engine.extract_hog(random_images[0])
        v2 = engine.extract_hog(random_images[1])
        assert not np.allclose(v1, v2)

    def test_consistent_dimension(self, engine: MLEngine, random_images):
        """All images resized to max 128 → same HOG dimension."""
        dims = {engine.extract_hog(p).shape[0] for p in random_images}
        assert len(dims) == 1  # all the same

    def test_resize_param_affects_dimension(self, random_images):
        """Smaller resize → fewer cells → shorter vector."""
        eng_small  = MLEngine(hog_resize=64)
        eng_large  = MLEngine(hog_resize=128)
        v_small = eng_small.extract_hog(random_images[0])
        v_large = eng_large.extract_hog(random_images[0])
        assert v_small.shape[0] < v_large.shape[0]

    def test_nonexistent_file_raises(self, engine: MLEngine, tmp_path):
        fake = tmp_path / "ghost.png"
        with pytest.raises(FileNotFoundError):
            engine.extract_hog(fake)

    def test_batch(self, engine: MLEngine, random_images):
        batch = engine.extract_hog_batch(random_images)
        assert batch.shape[0] == len(random_images)
        assert batch.shape[1] > 0
        # All rows have the same dimension (images resized to max_dim)
        assert batch.ndim == 2


# ===================================================================
# 3. Similarity calculation
# ===================================================================

class TestCalculateSimilarity:

    # --- Cosine ---

    def test_cosine_identical(self, engine: MLEngine):
        v = np.array([1.0, 2.0, 3.0])
        assert pytest.approx(engine.calculate_similarity(v, v, metric="cosine")) == 1.0

    def test_cosine_orthogonal(self, engine: MLEngine):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert pytest.approx(engine.calculate_similarity(v1, v2, metric="cosine"), abs=1e-9) == 0.0

    def test_cosine_opposite(self, engine: MLEngine):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert pytest.approx(engine.calculate_similarity(v1, v2, metric="cosine")) == -1.0

    def test_cosine_scaled_invariant(self, engine: MLEngine):
        """Cosine similarity is invariant to scaling."""
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = v1 * 42.0
        assert pytest.approx(engine.calculate_similarity(v1, v2, metric="cosine")) == 1.0

    def test_cosine_zero_vector(self, engine: MLEngine):
        v1 = np.array([1.0, 2.0])
        v2 = np.array([0.0, 0.0])
        assert engine.calculate_similarity(v1, v2, metric="cosine") == 0.0

    # --- Euclidean ---

    def test_euclidean_identical(self, engine: MLEngine):
        v = np.array([1.0, 2.0, 3.0])
        assert pytest.approx(engine.calculate_similarity(v, v, metric="euclidean")) == 1.0

    def test_euclidean_far_apart(self, engine: MLEngine):
        v1 = np.array([0.0, 0.0])
        v2 = np.array([100.0, 100.0])
        sim = engine.calculate_similarity(v1, v2, metric="euclidean")
        # distance = sqrt(20000) ≈ 141.4 → similarity ≈ 1/142.4 ≈ 0.007
        assert 0.0 < sim < 0.01

    def test_euclidean_range(self, engine: MLEngine):
        """Euclidean similarity should always be in (0, 1]."""
        rng = np.random.default_rng(99)
        for _ in range(20):
            v1 = rng.random(64)
            v2 = rng.random(64)
            sim = engine.calculate_similarity(v1, v2, metric="euclidean")
            assert 0.0 < sim <= 1.0

    # --- Edge cases ---

    def test_shape_mismatch_raises(self, engine: MLEngine):
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="shape mismatch"):
            engine.calculate_similarity(v1, v2)

    def test_unknown_metric_raises(self, engine: MLEngine):
        v1 = np.array([1.0])
        v2 = np.array([1.0])
        with pytest.raises(ValueError, match="Unknown metric"):
            engine.calculate_similarity(v1, v2, metric="manhattan")  # type: ignore[arg-type]

    def test_accepts_lists(self, engine: MLEngine):
        """Should accept plain Python lists (converted internally)."""
        sim = engine.calculate_similarity([1, 0, 0], [1, 0, 0])
        assert pytest.approx(sim) == 1.0

    # --- Cross-feature similarity ---

    def test_histogram_self_similarity_is_one(self, engine: MLEngine, random_images):
        """Same image's histogram compared with itself → cosine = 1."""
        vec = engine.extract_color_histogram(random_images[0])
        assert pytest.approx(engine.calculate_similarity(vec, vec)) == 1.0

    def test_hog_self_similarity_is_one(self, engine: MLEngine, random_images):
        """Same image's HOG compared with itself → cosine = 1."""
        vec = engine.extract_hog(random_images[0])
        assert pytest.approx(engine.calculate_similarity(vec, vec)) == 1.0


# ===================================================================
# 4. Combined traditional vector (extract_traditional_vector)
# ===================================================================

class TestTraditionalVector:

    def test_output_shape_default(self, engine: MLEngine, random_images):
        """Default square_size=64 → color(94) + HOG(1764) = 1858."""
        vec = engine.extract_traditional_vector(random_images[0])
        assert vec.ndim == 1
        assert vec.shape[0] == 1858, f"Expected 1858, got {vec.shape[0]}"

    def test_l2_normalized(self, engine: MLEngine, random_images):
        """Default behaviour: combined vector should be L2-normalised."""
        vec = engine.extract_traditional_vector(random_images[0])
        assert pytest.approx(np.linalg.norm(vec), abs=1e-6) == 1.0

    def test_deterministic(self, engine: MLEngine, random_images):
        """Same image → same combined vector every time."""
        v1 = engine.extract_traditional_vector(random_images[0])
        v2 = engine.extract_traditional_vector(random_images[0])
        np.testing.assert_array_almost_equal(v1, v2)

    def test_different_images_differ(self, engine: MLEngine, random_images):
        """Two different random images should yield different combined vectors."""
        v1 = engine.extract_traditional_vector(random_images[0])
        v2 = engine.extract_traditional_vector(random_images[1])
        assert not np.allclose(v1, v2, atol=1e-3)

    def test_custom_square_size(self, random_images):
        """Square_size=32 → HOG dimension should be smaller than default 64."""
        engine = MLEngine()
        v64 = engine.extract_traditional_vector(random_images[0], square_size=64)
        v32 = engine.extract_traditional_vector(random_images[0], square_size=32)
        # Colour part is always 94; HOG part shrinks with smaller square
        assert v32.shape[0] < v64.shape[0]
        # colour dim fixed
        assert v64.shape[0] == 1858

    def test_unnormalized(self, engine: MLEngine, random_images):
        """With normalize=False the norm is not forced to 1."""
        vec = engine.extract_traditional_vector(random_images[0], normalize=False)
        assert vec.shape[0] == 1858
        assert vec.dtype == np.float64

    def test_batch(self, engine: MLEngine, random_images):
        """Batch extraction returns (N, 1858)."""
        batch = engine.extract_traditional_vector_batch(random_images)
        assert batch.shape == (len(random_images), 1858)

    def test_self_similarity_is_one(self, engine: MLEngine, random_images):
        """A combined vector compared with itself → cosine = 1."""
        vec = engine.extract_traditional_vector(random_images[0])
        assert pytest.approx(engine.calculate_similarity(vec, vec)) == 1.0

    def test_color_and_texture_separation(self, engine: MLEngine, solid_images):
        """Solid colours should have different combined vectors."""
        v_red = engine.extract_traditional_vector(solid_images[0])   # red
        v_blue = engine.extract_traditional_vector(solid_images[2])  # blue
        # Different solid colours → different vectors
        assert not np.allclose(v_red, v_blue, atol=1e-3)

    def test_nonexistent_file_raises(self, engine: MLEngine, tmp_path):
        fake = tmp_path / "ghost_combined.png"
        with pytest.raises(FileNotFoundError):
            engine.extract_traditional_vector(fake)
