"""
core.dl_engine — Deep-learning engine: YOLO object detection + ResNet feature extraction.

Wraps the existing ``ResNetFeatureExtractor`` and ``YOLODetector`` with a
clean, unified API that accepts image paths directly — consistent with the
``MLEngine`` interface.

Examples
--------
>>> engine = DLEngine()
>>> detections = engine.detect_objects("photo.jpg")
>>> embedding  = engine.extract_deep_features("photo.jpg")   # 2048-d L2-norm
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import numpy as np
import torch
from config.settings import settings
from PIL import Image

from core.detector.yolo_detector import YOLODetector
from core.feature_extractor.resnet_extractor import ResNetFeatureExtractor

logger = logging.getLogger(__name__)

# Feature dimension for ResNet-50 (fixed)
RESNET50_FEATURE_DIM: Final[int] = 2048


class DLEngine:
    """
    Deep-learning engine combining YOLO detection + ResNet feature extraction.

    Parameters
    ----------
    yolo_model : path or name of the YOLO checkpoint.
        Defaults to ``settings.YOLO_MODEL`` (e.g. ``"yolov8n.pt"``).
    resnet_model : ResNet variant name.
        Defaults to ``settings.RESNET_MODEL`` (e.g. ``"resnet50"``).
    device : ``"cuda"`` / ``"cpu"`` / ``None`` (auto-detect).
    yolo_confidence : detection confidence threshold.
    lazy_load : if ``True`` (default), defer model loading until first use.
        If ``False``, load both models immediately on construction.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        yolo_model: str | None = None,
        resnet_model: str | None = None,
        device: str | None = None,
        yolo_confidence: float = 0.25,
        lazy_load: bool = True,
        pretrained: bool = True,
    ) -> None:
        self._yolo_model = yolo_model or settings.YOLO_MODEL
        self._resnet_model = resnet_model or settings.RESNET_MODEL
        self._yolo_confidence = yolo_confidence
        self._pretrained = pretrained

        # Auto-detect device: prefer CUDA when available
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Lazy-loaded model references (None until first use)
        self._yolo: YOLODetector | None = None
        self._resnet: ResNetFeatureExtractor | None = None

        logger.info(
            "DLEngine initialising — YOLO=%s, ResNet=%s, device=%s (lazy=%s)",
            self._yolo_model,
            self._resnet_model,
            self.device,
            lazy_load,
        )

        if not lazy_load:
            # Force-load both models now
            _ = self.yolo
            _ = self.resnet

    # ------------------------------------------------------------------
    # Model properties (lazy loading)
    # ------------------------------------------------------------------

    @property
    def yolo(self) -> YOLODetector:
        """YOLO object detector (lazy-loaded)."""
        if self._yolo is None:
            logger.info("Loading YOLO model: %s …", self._yolo_model)
            self._yolo = YOLODetector(
                model_path=self._yolo_model,
                confidence=self._yolo_confidence,
            )
        return self._yolo

    @property
    def resnet(self) -> ResNetFeatureExtractor:
        """ResNet feature extractor (lazy-loaded)."""
        if self._resnet is None:
            logger.info("Loading ResNet model: %s (pretrained=%s) …", self._resnet_model, self._pretrained)
            self._resnet = ResNetFeatureExtractor(
                model_name=self._resnet_model,
                device=str(self.device),
                pretrained=self._pretrained,
            )
        return self._resnet

    # ------------------------------------------------------------------
    # 1. Object detection
    # ------------------------------------------------------------------

    def detect_objects(
        self,
        image_path: str | Path,
        *,
        conf: float | None = None,
    ) -> list[dict]:
        """
        Detect objects in an image using YOLO.

        Parameters
        ----------
        image_path : path to the image file.
        conf : optional confidence threshold (overrides instance default).

        Returns
        -------
        list[dict]
            Each dict has the keys:

            * ``label``  — class name (e.g. ``"person"``).
            * ``confidence`` — detection score in [0, 1].
            * ``bbox``  — ``[xmin, ymin, xmax, ymax]`` in pixel coordinates.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        detections = self.yolo.detect_file(path, conf=conf if conf is not None else self._yolo_confidence)

        results = []
        for det in detections:
            results.append({
                "label": det.class_name,
                "confidence": round(float(det.confidence), 4),
                "bbox": [
                    round(det.bbox[0], 2),
                    round(det.bbox[1], 2),
                    round(det.bbox[2], 2),
                    round(det.bbox[3], 2),
                ],
            })

        logger.debug("detect_objects: %s → %d detections", path, len(results))
        return results

    # ------------------------------------------------------------------
    # 2. Deep feature extraction (ResNet)
    # ------------------------------------------------------------------

    def extract_deep_features(
        self,
        image_path: str | Path,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract a 2048-dimensional semantic feature vector using ResNet-50.

        The image is preprocessed with standard ImageNet transforms and
        passed through the ResNet backbone (final FC layer removed).
        The output is L2-normalised by default.

        Parameters
        ----------
        image_path : path to the image file.
        normalize : L2-normalise the returned vector (default ``True``).

        Returns
        -------
        np.ndarray
            1-D float64 feature vector of length ``RESNET50_FEATURE_DIM``.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        with Image.open(path) as pil_img:
            image = pil_img.convert("RGB")

        with torch.no_grad():
            embedding = self.resnet.extract(image)  # torch.Tensor (2048,)

        feature_vec = embedding.numpy().astype(np.float64)

        if normalize:
            norm = np.linalg.norm(feature_vec)
            if norm > 0:
                feature_vec = feature_vec / norm

        logger.debug(
            "extract_deep_features: %s → dim=%d, norm=%.4f",
            path,
            feature_vec.shape[0],
            np.linalg.norm(feature_vec),
        )
        return feature_vec

    # ------------------------------------------------------------------
    # Convenience: batch extraction
    # ------------------------------------------------------------------

    def extract_deep_features_batch(
        self,
        image_paths: list[str | Path],
        **kwargs,
    ) -> np.ndarray:
        """Extract ResNet features for a list of images → ``(N, 2048)`` array."""
        vectors = [self.extract_deep_features(p, **kwargs) for p in image_paths]
        return np.stack(vectors)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def info(self) -> dict:
        """Return a summary of the engine configuration."""
        return {
            "yolo_model": self._yolo_model,
            "resnet_model": self._resnet_model,
            "device": str(self.device),
            "yolo_confidence": self._yolo_confidence,
            "pretrained": self._pretrained,
            "yolo_loaded": self._yolo is not None,
            "resnet_loaded": self._resnet is not None,
        }


__all__ = ["DLEngine", "RESNET50_FEATURE_DIM"]
