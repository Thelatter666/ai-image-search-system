"""
Object detection using YOLOv8 (via Ultralytics).

Returns bounding boxes + class labels for detected objects in an image.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from config.settings import settings
from ultralytics import YOLO

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detected object."""
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]   # x1, y1, x2, y2

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


class YOLODetector:
    """Thin wrapper around Ultralytics YOLOv8."""

    def __init__(self, model_path: str | None = None, confidence: float = 0.25) -> None:
        self.model_path = model_path or settings.YOLO_MODEL
        self.confidence = confidence
        self._model: YOLO | None = None
        logger.info("YOLO detector initialized (model=%s)", self.model_path)

    @property
    def model(self) -> YOLO:
        if self._model is None:
            self._model = YOLO(self.model_path)
        return self._model

    def detect(self, image: np.ndarray, conf: float | None = None) -> list[Detection]:
        """Run detection on a BGR numpy array. Returns list of ``Detection``."""
        threshold = conf if conf is not None else self.confidence
        results = self.model(image, conf=threshold, verbose=False)
        return self._parse_results(results)

    def detect_file(self, path: str | Path, **kwargs) -> list[Detection]:
        """Run detection on an image file path."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        results = self.model(str(path), conf=kwargs.get("conf", self.confidence), verbose=False)
        return self._parse_results(results)

    def _parse_results(self, results: Sequence) -> list[Detection]:
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                cls_id = int(boxes.cls[i].item())
                cls_name = result.names.get(cls_id, str(cls_id))
                score = float(boxes.conf[i].item())
                detections.append(Detection(
                    class_id=cls_id, class_name=cls_name, confidence=score,
                    bbox=(x1, y1, x2, y2),
                ))
        return detections


__all__ = ["YOLODetector", "Detection"]
