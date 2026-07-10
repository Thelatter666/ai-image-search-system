"""
Test core feature extractor.

Uses randomly-initialised models (pretrained=False) to keep tests fast and offline.
"""

import numpy as np
import pytest
import torch
from PIL import Image


def _make_random_image(size: tuple[int, int] = (200, 300)) -> Image.Image:
    """Create a random RGB PIL Image.  size = (height, width)."""
    arr = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


# ---------- ResNet ----------

class TestResNetFeatureExtractor:
    """Test ResNet feature extraction (no pretrained weights needed)."""

    def test_import(self):
        from core.feature_extractor import ResNetFeatureExtractor
        assert ResNetFeatureExtractor is not None

    def test_extractor_init_small_model(self):
        from core.feature_extractor import ResNetFeatureExtractor
        extractor = ResNetFeatureExtractor(model_name="resnet18", device="cpu", pretrained=False)
        assert extractor.model is not None

    def test_extract_returns_correct_shape(self):
        """resnet18 produces 512-d embeddings."""
        from core.feature_extractor import ResNetFeatureExtractor
        extractor = ResNetFeatureExtractor(model_name="resnet18", device="cpu", pretrained=False)
        img = _make_random_image()
        embedding = extractor.extract(img)
        assert isinstance(embedding, torch.Tensor)
        assert embedding.shape == (512,)

    def test_extract_batch(self):
        from core.feature_extractor import ResNetFeatureExtractor
        extractor = ResNetFeatureExtractor(model_name="resnet18", device="cpu", pretrained=False)
        images = [_make_random_image() for _ in range(3)]
        embeddings = extractor.extract_batch(images)
        assert embeddings.shape == (3, 512)

    def test_extract_batch_single_image(self):
        """extract_batch with a single image should still return (1, dim), not scalar."""
        from core.feature_extractor import ResNetFeatureExtractor
        extractor = ResNetFeatureExtractor(model_name="resnet18", device="cpu", pretrained=False)
        images = [_make_random_image()]
        embeddings = extractor.extract_batch(images)
        assert embeddings.shape == (1, 512)

    def test_resnet50_shape(self):
        """resnet50 should produce 2048-d embeddings."""
        from core.feature_extractor import ResNetFeatureExtractor
        extractor = ResNetFeatureExtractor(model_name="resnet50", device="cpu", pretrained=False)
        img = _make_random_image()
        embedding = extractor.extract(img)
        assert embedding.shape == (2048,)

    def test_invalid_model_raises(self):
        from core.feature_extractor import ResNetFeatureExtractor
        with pytest.raises(ValueError, match="Unsupported model"):
            ResNetFeatureExtractor(model_name="resnet999", device="cpu")


# ---------- Image processing utilities ----------

class TestImageProcessingUtils:
    """Test OpenCV / scikit-image utilities."""

    def test_load_and_resize(self, tmp_path):
        from core.image_processing import load_image, resize_image

        img = _make_random_image((600, 800))  # height=600, width=800
        path = tmp_path / "test.png"
        img.save(str(path))

        loaded = load_image(path)
        assert loaded.shape == (600, 800, 3)

        resized = resize_image(loaded, max_dim=400)
        assert max(resized.shape[:2]) <= 400

    def test_histogram(self):
        from core.image_processing import compute_histogram, histogram_similarity

        arr1 = np.array(_make_random_image())[:, :, ::-1].copy()
        arr2 = np.array(_make_random_image())[:, :, ::-1].copy()

        h1 = compute_histogram(arr1)
        h2 = compute_histogram(arr2)
        assert h1.shape == h2.shape
        assert 0 <= histogram_similarity(h1, h2) <= 1

    def test_structural_similarity(self):
        from core.image_processing import structural_similarity

        img = np.array(_make_random_image((100, 100)))[:, :, ::-1].copy()
        # Identical images should give SSIM ≈ 1.0
        assert structural_similarity(img, img) > 0.99

    def test_edge_density(self):
        from core.image_processing import edge_density

        img = np.array(_make_random_image((100, 100)))[:, :, ::-1].copy()
        density = edge_density(img)
        assert 0.0 <= density <= 1.0
