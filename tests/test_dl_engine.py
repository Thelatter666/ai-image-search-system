"""
Tests for core.dl_engine.DLEngine — YOLO detection + ResNet feature extraction.

Uses ``pretrained=False`` for ResNet to avoid network downloads.
YOLO tests require the model checkpoint; they are marked so they can be
skipped gracefully if the model cannot be downloaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from core.dl_engine import RESNET50_FEATURE_DIM, DLEngine
from PIL import Image

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def engine() -> DLEngine:
    """DLEngine with random (non-pretrained) ResNet weights — no network needed."""
    return DLEngine(
        resnet_model="resnet50",
        device="cpu",
        pretrained=False,
        lazy_load=True,
    )


@pytest.fixture()
def test_images(tmp_path: Path) -> list[Path]:
    """Generate deterministic test images."""
    rng = np.random.default_rng(seed=123)
    paths: list[Path] = []

    # 3 random-colour images
    for i in range(3):
        arr = rng.integers(0, 256, (320, 480, 3), dtype=np.uint8)
        path = tmp_path / f"test_{i}.png"
        Image.fromarray(arr).save(str(path))
        paths.append(path)

    # 1 solid-colour image (for predictability)
    arr_solid = np.full((224, 224, 3), 128, dtype=np.uint8)
    path_solid = tmp_path / "solid_gray.png"
    Image.fromarray(arr_solid).save(str(path_solid))
    paths.append(path_solid)

    return paths


# ===================================================================
# 1. Construction & configuration
# ===================================================================

class TestDLEngineInit:

    def test_default_construction(self):
        """Engine can be created with defaults (lazy, no model download)."""
        eng = DLEngine(lazy_load=True)
        assert eng.device.type in ("cpu", "cuda")

    def test_explicit_cpu(self):
        eng = DLEngine(device="cpu", lazy_load=True)
        assert str(eng.device) == "cpu"

    def test_info_before_load(self):
        eng = DLEngine(device="cpu", lazy_load=True)
        info = eng.info()
        assert info["device"] == "cpu"
        assert info["yolo_loaded"] is False
        assert info["resnet_loaded"] is False

    def test_lazy_loading(self, engine: DLEngine):
        """Models should not be loaded until first use."""
        assert engine._yolo is None
        assert engine._resnet is None

    def test_eager_loading_resnet(self):
        """With lazy_load=False, ResNet should load immediately."""
        eng = DLEngine(
            resnet_model="resnet18",
            device="cpu",
            pretrained=False,
            lazy_load=False,
        )
        assert eng._resnet is not None
        assert eng.info()["resnet_loaded"] is True

    def test_invalid_resnet_model(self):
        with pytest.raises(ValueError, match="Unsupported model"):
            DLEngine(
                resnet_model="resnet999",
                device="cpu",
                pretrained=False,
                lazy_load=False,
            )


# ===================================================================
# 2. Deep feature extraction (ResNet)
# ===================================================================

class TestDeepFeatureExtraction:

    def test_output_shape(self, engine: DLEngine, test_images):
        """ResNet-50 should produce a 2048-d vector."""
        vec = engine.extract_deep_features(test_images[0])
        assert vec.ndim == 1
        assert vec.shape[0] == RESNET50_FEATURE_DIM

    def test_l2_normalized(self, engine: DLEngine, test_images):
        """Default behaviour: vector should be L2-normalised."""
        vec = engine.extract_deep_features(test_images[0])
        assert pytest.approx(np.linalg.norm(vec), abs=1e-5) == 1.0

    def test_unnormalized(self, engine: DLEngine, test_images):
        """With normalize=False the norm is *not* forced to 1."""
        vec = engine.extract_deep_features(test_images[0], normalize=False)
        # Should be a valid float vector (non-zero for any real image)
        assert vec.dtype == np.float64
        assert vec.shape[0] == RESNET50_FEATURE_DIM

    def test_deterministic(self, engine: DLEngine, test_images):
        """Same image → same embedding."""
        v1 = engine.extract_deep_features(test_images[0])
        v2 = engine.extract_deep_features(test_images[0])
        np.testing.assert_array_almost_equal(v1, v2)

    def test_different_images_differ(self, engine: DLEngine, test_images):
        """Different random images should yield different embeddings."""
        v1 = engine.extract_deep_features(test_images[0])
        v2 = engine.extract_deep_features(test_images[1])
        assert not np.allclose(v1, v2, atol=1e-3)

    def test_self_similarity_is_one(self, engine: DLEngine, test_images):
        """Cosine similarity of a vector with itself = 1.0."""
        v = engine.extract_deep_features(test_images[0])
        norm = np.linalg.norm(v)
        if norm > 0:
            sim = float(np.dot(v, v) / (norm * norm))
            assert pytest.approx(sim, abs=1e-6) == 1.0

    def test_resnet_loaded_after_extraction(self, engine: DLEngine, test_images):
        """After first extraction, ResNet should be loaded."""
        assert engine._resnet is None
        _ = engine.extract_deep_features(test_images[0])
        assert engine._resnet is not None
        assert engine.info()["resnet_loaded"] is True

    def test_nonexistent_file_raises(self, engine: DLEngine, tmp_path):
        fake = tmp_path / "does_not_exist.jpg"
        with pytest.raises(FileNotFoundError):
            engine.extract_deep_features(fake)

    def test_batch_extraction(self, engine: DLEngine, test_images):
        """Batch extraction returns (N, 2048)."""
        batch = engine.extract_deep_features_batch(test_images[:3])
        assert batch.shape == (3, RESNET50_FEATURE_DIM)
        # Each row should be L2-normalised
        for i in range(3):
            assert pytest.approx(np.linalg.norm(batch[i]), abs=1e-5) == 1.0

    def test_resnet18_dim(self, test_images):
        """ResNet-18 should produce a 512-d vector."""
        eng = DLEngine(
            resnet_model="resnet18",
            device="cpu",
            pretrained=False,
            lazy_load=True,
        )
        vec = eng.extract_deep_features(test_images[0])
        assert vec.shape[0] == 512


# ===================================================================
# 3. Object detection (YOLO) — requires model download
# ===================================================================

class TestObjectDetection:
    """
    YOLO tests require downloading the model weights.
    They are marked with ``yolo`` so you can run them separately:
        pytest tests/test_dl_engine.py -v -m yolo
    Or skip them:
        pytest tests/test_dl_engine.py -v -m "not yolo"
    """

    @pytest.mark.yolo
    def test_detect_objects_returns_list(self, test_images):
        """detect_objects should return a list of dicts."""
        eng = DLEngine(device="cpu", pretrained=True, lazy_load=True)
        detections = eng.detect_objects(test_images[0])
        assert isinstance(detections, list)
        for det in detections:
            assert "label" in det
            assert "confidence" in det
            assert "bbox" in det
            assert isinstance(det["label"], str)
            assert isinstance(det["confidence"], float)
            assert isinstance(det["bbox"], list)
            assert len(det["bbox"]) == 4
            # bbox values should be non-negative
            for val in det["bbox"]:
                assert val >= 0

    @pytest.mark.yolo
    def test_detect_objects_confidence_range(self, test_images):
        """All confidences should be in [0, 1]."""
        eng = DLEngine(device="cpu", pretrained=True, lazy_load=True)
        detections = eng.detect_objects(test_images[0])
        for det in detections:
            assert 0.0 <= det["confidence"] <= 1.0

    @pytest.mark.yolo
    def test_detect_objects_solid_image_few_detections(self, test_images):
        """A solid-colour image should produce very few (likely 0) detections."""
        eng = DLEngine(device="cpu", pretrained=True, yolo_confidence=0.5, lazy_load=True)
        solid_img = test_images[-1]  # solid_gray.png
        detections = eng.detect_objects(solid_img)
        assert len(detections) <= 2  # random noise unlikely to trigger many detections

    @pytest.mark.yolo
    def test_yolo_loaded_after_detection(self, test_images):
        eng = DLEngine(device="cpu", pretrained=True, lazy_load=True)
        assert eng._yolo is None
        _ = eng.detect_objects(test_images[0])
        assert eng._yolo is not None
        assert eng.info()["yolo_loaded"] is True

    def test_detect_nonexistent_file_raises(self):
        """Should raise FileNotFoundError for missing images (before model loads)."""
        eng = DLEngine(device="cpu", lazy_load=True)
        fake = Path("/tmp/nonexistent_image_12345.jpg")
        with pytest.raises(FileNotFoundError):
            eng.detect_objects(fake)


# ===================================================================
# 4. Integration: both engines together
# ===================================================================

class TestIntegration:

    def test_info_dict(self, engine: DLEngine, test_images):
        """info() should reflect state changes."""
        info_before = engine.info()
        assert info_before["resnet_loaded"] is False

        _ = engine.extract_deep_features(test_images[0])
        info_after = engine.info()
        assert info_after["resnet_loaded"] is True

    def test_ml_and_dl_consistency(self, test_images):
        """
        Both MLEngine and DLEngine should produce vectors from the same image.
        (They don't need to be similar — just that both work.)
        """
        from core.ml_engine import MLEngine

        ml = MLEngine()
        dl = DLEngine(device="cpu", pretrained=False, lazy_load=True)

        ml_hist = ml.extract_color_histogram(test_images[0])
        dl_feat = dl.extract_deep_features(test_images[0])

        assert ml_hist.ndim == 1
        assert dl_feat.ndim == 1
        assert ml_hist.shape[0] > 0
        assert dl_feat.shape[0] == RESNET50_FEATURE_DIM
