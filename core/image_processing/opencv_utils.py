"""
Traditional image processing utilities — OpenCV & scikit-image.

Covers: resizing, colour-space conversion, edge detection, histogram
computation, quality assessment, and perceptual hashing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from config.settings import settings
from scipy.fft import dct as scipy_dct
from skimage import metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk as BGR numpy array (OpenCV convention)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def resize_image(image: np.ndarray, max_dim: int | None = None) -> np.ndarray:
    """Resize so the longest side ≤ max_dim, preserving aspect ratio."""
    if max_dim is None:
        max_dim = settings.IMAGE_MAX_SIZE
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def compute_histogram(image: np.ndarray, bins: int = 64) -> np.ndarray:
    """Compute a normalised HSV histogram (flattened) for colour similarity."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def histogram_similarity(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Bhattacharyya distance → similarity score in [0, 1]."""
    return float(1.0 - cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))


def compute_phash(image: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """Perceptual hash via DCT. Returns a flat binary array."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    resized = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    # DCT directly on the grayscale image (already single-channel)
    dct_result = scipy_dct(scipy_dct(resized, axis=0, norm="ortho"), axis=1, norm="ortho")
    median = np.median(dct_result)
    return (dct_result > median).flatten().astype(np.uint8)


def edge_density(image: np.ndarray) -> float:
    """Fraction of edge pixels via Canny."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return float(np.count_nonzero(edges)) / edges.size


def structural_similarity(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """SSIM between two BGR images (converted to gray internally)."""
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    # Ensure same size
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]))
    return float(metrics.structural_similarity(gray_a, gray_b))


__all__ = [
    "load_image",
    "resize_image",
    "compute_histogram",
    "histogram_similarity",
    "compute_phash",
    "edge_density",
    "structural_similarity",
]
