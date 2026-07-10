"""
Image feature extraction using pre-trained ResNet models.

Produces a high-dimensional embedding (2048-d for ResNet-50) for each image,
suitable for similarity search via pgvector.
"""

from __future__ import annotations

import logging
from typing import Final

import torch
import torch.nn as nn
from config.settings import settings
from PIL import Image
from torchvision import models, transforms

logger = logging.getLogger(__name__)

# Mapping of model name → (constructor, weights enum)
_MODEL_REGISTRY: Final[dict] = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "resnet101": (models.resnet101, models.ResNet101_Weights.DEFAULT),
}

# Standard ImageNet preprocessing
_PREPROCESS: Final = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ResNetFeatureExtractor:
    """Wraps a pre-trained ResNet and exposes ``extract(image) -> Tensor``."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        pretrained: bool = True,
    ) -> None:
        self.model_name = model_name or settings.RESNET_MODEL
        if self.model_name not in _MODEL_REGISTRY:
            raise ValueError(f"Unsupported model: {self.model_name}. Choose from {list(_MODEL_REGISTRY)}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        constructor, weights_enum = _MODEL_REGISTRY[self.model_name]
        weights = weights_enum if pretrained else None
        backbone = constructor(weights=weights)

        # Remove the final FC layer — we want the 2048-d (or 512-d) embedding
        self.model = nn.Sequential(*list(backbone.children())[:-1])
        self.model.to(self.device)
        self.model.eval()

        logger.info("Loaded ResNet feature extractor: %s on %s", self.model_name, self.device)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a PIL Image into a batch of 1."""
        tensor = _PREPROCESS(image.convert("RGB"))
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract(self, image: Image.Image) -> torch.Tensor:
        """Return a 1-D feature vector (embedding_dim,)."""
        batch = self.preprocess(image)
        features = self.model(batch)
        return features.squeeze().cpu()

    @torch.no_grad()
    def extract_batch(self, images: list[Image.Image]) -> torch.Tensor:
        """Return stacked embeddings for a list of images (N, embedding_dim)."""
        if not images:
            return torch.empty(0)
        batch = torch.cat([self.preprocess(img) for img in images])
        features = self.model(batch)
        # Use view instead of squeeze to avoid collapsing single-item batches
        return features.view(features.size(0), -1).cpu()


__all__ = ["ResNetFeatureExtractor"]
