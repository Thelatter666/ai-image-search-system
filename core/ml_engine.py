"""
core.ml_engine — Traditional ML feature extraction engine.

Provides colour-histogram (HSV), HOG (Histogram of Oriented Gradients),
and vector-similarity utilities for image retrieval.

Designed as a **stateless** engine: every method accepts an image path
and returns a deterministic feature vector.  The class exists mainly to
centralise default parameters and keep the public API clean.

Examples
--------
>>> engine = MLEngine()
>>> hist   = engine.extract_color_histogram("photo.jpg")
>>> hog    = engine.extract_hog("photo.jpg")
>>> sim    = engine.calculate_similarity(hist, engine.extract_color_histogram("other.jpg"))
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from skimage import feature as sk_feature

from core.image_processing.opencv_utils import load_image, resize_image

logger = logging.getLogger(__name__)

# Type alias for supported similarity metrics
SimilarityMetric = Literal["cosine", "euclidean"]


class MLEngine:
    """
    Traditional (non-deep-learning) image feature extraction engine.

    Parameters
    ----------
    hog_resize : int
        Images are resized so the longest side ≤ *hog_resize* before HOG
        computation.  Keeps output dimensions predictable and fast.
    hog_pixels_per_cell : tuple[int, int]
        HOG cell size in pixels.  Smaller → more detail, larger vector.
    hog_cells_per_block : tuple[int, int]
        HOG block size in cells.  Standard is (2, 2).
    hog_orientations : int
        Number of gradient orientation bins (standard: 9).
    hist_bins : tuple[int, int, int]
        Number of histogram bins for (H, S, V) channels.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        hog_resize: int = 128,
        hog_pixels_per_cell: tuple[int, int] = (8, 8),
        hog_cells_per_block: tuple[int, int] = (2, 2),
        hog_orientations: int = 9,
        hist_bins: tuple[int, int, int] = (30, 32, 32),
    ) -> None:
        self.hog_resize = hog_resize
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block
        self.hog_orientations = hog_orientations
        self.hist_bins = hist_bins

        logger.info(
            "MLEngine ready — HOG resize=%d, ppc=%s, cpb=%s, orient=%d | hist bins=%s",
            hog_resize,
            hog_pixels_per_cell,
            hog_cells_per_block,
            hog_orientations,
            hist_bins,
        )

    # ------------------------------------------------------------------
    # 1. Colour histogram (HSV)
    # ------------------------------------------------------------------

    def extract_color_histogram(
        self,
        image_path: str | Path,
        *,
        bins: tuple[int, int, int] | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract a normalised HSV colour histogram from an image.

        The histogram is computed **per channel** and the three 1-D
        histograms are concatenated into a single feature vector.

        Parameters
        ----------
        image_path : path to the image file.
        bins : ``(H_bins, S_bins, V_bins)``.  Defaults to ``self.hist_bins``.
        normalize : L2-normalise the resulting vector (default ``True``).

        Returns
        -------
        np.ndarray
            1-D feature vector of length ``sum(bins)`` (e.g. 94).
        """
        h_bins, s_bins, v_bins = bins or self.hist_bins

        # Load & convert to HSV
        bgr = load_image(image_path)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # OpenCV HSV ranges: H ∈ [0,180), S ∈ [0,256), V ∈ [0,256)
        hist_h = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).flatten()
        hist_v = cv2.calcHist([hsv], [2], None, [v_bins], [0, 256]).flatten()

        # Concatenate per-channel histograms
        feature_vec = np.concatenate([hist_h, hist_s, hist_v])

        if normalize:
            norm = np.linalg.norm(feature_vec)
            if norm > 0:
                feature_vec = feature_vec / norm

        logger.debug(
            "color_histogram: %s → dim=%d", image_path, feature_vec.shape[0]
        )
        return feature_vec

    # ------------------------------------------------------------------
    # 2. HOG (Histogram of Oriented Gradients)
    # ------------------------------------------------------------------

    def extract_hog(
        self,
        image_path: str | Path,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract HOG features from an image.

        The image is first resized (longest side ≤ ``self.hog_resize``)
        and converted to grayscale before HOG computation, so the output
        vector has a **deterministic** length regardless of input size.

        Parameters
        ----------
        image_path : path to the image file.
        normalize : L2-normalise the resulting vector (default ``True``).

        Returns
        -------
        np.ndarray
            1-D normalised HOG feature vector.
        """
        # Load, resize for consistent dimensions, convert to grayscale
        bgr = load_image(image_path)
        resized = resize_image(bgr, max_dim=self.hog_resize)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # scikit-image HOG
        hog_descriptor = sk_feature.hog(
            gray,
            orientations=self.hog_orientations,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            block_norm="L2-Hys",
            visualize=False,
        )

        feature_vec = hog_descriptor.astype(np.float64)

        if normalize:
            norm = np.linalg.norm(feature_vec)
            if norm > 0:
                feature_vec = feature_vec / norm

        logger.debug(
            "HOG: %s → resized %s → dim=%d",
            image_path,
            resized.shape[:2],
            feature_vec.shape[0],
        )
        return feature_vec

    # ------------------------------------------------------------------
    # 3. Similarity calculation
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_similarity(
        vec1: np.ndarray,
        vec2: np.ndarray,
        metric: SimilarityMetric = "cosine",
    ) -> float:
        """
        Compute the similarity between two feature vectors.

        Parameters
        ----------
        vec1, vec2 : 1-D numpy arrays of the **same length**.
        metric : ``"cosine"`` or ``"euclidean"``.

            * **cosine** — returns cosine similarity in ``[-1, 1]``.
              Higher means more similar.  Identical vectors → ``1.0``.
            * **euclidean** — returns ``1 / (1 + ‖v1 − v2‖₂)`` mapped
              into ``(0, 1]`` so that *higher* also means more similar.
              Identical vectors → ``1.0``.

        Returns
        -------
        float
            Similarity score (higher = more similar).

        Raises
        ------
        ValueError
            If vectors have different shapes or an unknown metric is given.
        """
        vec1 = np.asarray(vec1, dtype=np.float64).ravel()
        vec2 = np.asarray(vec2, dtype=np.float64).ravel()

        if vec1.shape != vec2.shape:
            raise ValueError(
                f"Vector shape mismatch: {vec1.shape} vs {vec2.shape}"
            )

        if metric == "cosine":
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            if norm1 == 0.0 or norm2 == 0.0:
                return 0.0
            return float(np.dot(vec1, vec2) / (norm1 * norm2))

        elif metric == "euclidean":
            dist = np.linalg.norm(vec1 - vec2)
            # Map distance ∈ [0, ∞) → similarity ∈ (0, 1]
            return float(1.0 / (1.0 + dist))

        else:
            raise ValueError(
                f"Unknown metric '{metric}'. Choose 'cosine' or 'euclidean'."
            )

    # ------------------------------------------------------------------
    # 3. Combined traditional feature vector (fixed dimension)
    # ------------------------------------------------------------------

    def extract_traditional_vector(
        self,
        image_path: str | Path,
        *,
        square_size: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract a combined traditional feature vector with **fixed dimension**.

        Concatenates colour histogram (94-d) + HOG on a square-resized image
        (dimension depends on ``square_size``).  The HOG is computed on a
        ``square_size × square_size`` image to guarantee a deterministic
        output length regardless of the original aspect ratio.

        Default: ``square_size = 64`` → HOG dim = 1764 → total = **1858**.

        Parameters
        ----------
        image_path : path to the image file.
        square_size : side length of the square for HOG (default from settings).
        normalize : L2-normalise the combined vector (default ``True``).

        Returns
        -------
        np.ndarray
            1-D feature vector.  Default dimension = 1858.
        """
        from config.settings import settings as _settings

        sq = square_size or _settings.ML_HOG_SQUARE_SIZE

        # 1. Colour histogram (uses full-resolution image, always 94-d)
        color_hist = self.extract_color_histogram(image_path, normalize=False)

        # 2. HOG on square-resized image
        bgr = load_image(image_path)
        square_img = cv2.resize(bgr, (sq, sq), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(square_img, cv2.COLOR_BGR2GRAY)

        hog_descriptor = sk_feature.hog(
            gray,
            orientations=self.hog_orientations,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            block_norm="L2-Hys",
            visualize=False,
        )
        hog_vec = hog_descriptor.astype(np.float64)

        # Normalize each component independently before concatenation
        color_norm = np.linalg.norm(color_hist)
        if color_norm > 0:
            color_hist = color_hist / color_norm

        hog_norm = np.linalg.norm(hog_vec)
        if hog_norm > 0:
            hog_vec = hog_vec / hog_norm

        # Concatenate
        combined = np.concatenate([color_hist, hog_vec])

        if normalize:
            total_norm = np.linalg.norm(combined)
            if total_norm > 0:
                combined = combined / total_norm

        logger.debug(
            "traditional_vector: %s → square=%d, colour=%d + HOG=%d = %d",
            image_path,
            sq,
            color_hist.shape[0],
            hog_vec.shape[0],
            combined.shape[0],
        )
        return combined

    def extract_traditional_vector_batch(
        self,
        image_paths: list[str | Path],
        **kwargs,
    ) -> np.ndarray:
        """Extract combined traditional vectors → ``(N, dim)`` array."""
        vectors = [self.extract_traditional_vector(p, **kwargs) for p in image_paths]
        return np.stack(vectors)

    # ------------------------------------------------------------------
    # Convenience: batch helpers
    # ------------------------------------------------------------------

    def extract_color_histogram_batch(
        self,
        image_paths: list[str | Path],
        **kwargs,
    ) -> np.ndarray:
        """Extract colour histograms for a list of images → ``(N, dim)`` array."""
        vectors = [self.extract_color_histogram(p, **kwargs) for p in image_paths]
        return np.stack(vectors)

    def extract_hog_batch(
        self,
        image_paths: list[str | Path],
        **kwargs,
    ) -> np.ndarray:
        """Extract HOG features for a list of images → ``(N, dim)`` array."""
        vectors = [self.extract_hog(p, **kwargs) for p in image_paths]
        return np.stack(vectors)


__all__ = ["MLEngine", "SimilarityMetric"]
