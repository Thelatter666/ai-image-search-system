"""
AI Image Search System — global configuration.
"""

from pathlib import Path

from pydantic_settings import BaseSettings

# Project root (parent of config/)
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings — loaded from .env with sensible defaults."""

    # ---------- Database ----------
    DATABASE_URL: str = "postgresql://user:password@localhost:5432/ai_image_search"
    PGVECTOR_EXTENSION: bool = True

    # ---------- Model ----------
    RESNET_MODEL: str = "resnet50"
    YOLO_MODEL: str = "yolov8n.pt"

    # ---------- Vector dimensions (must match DB schema) ----------
    # Deep features from ResNet-50 (final FC removed)
    DEEP_VECTOR_DIM: int = 2048
    # Traditional ML features = colour histogram (30+32+32=94) + HOG on 64×64 square
    # (7×7 blocks × 2×2 cells × 9 orientations = 1764) → 94 + 1764 = 1858
    ML_VECTOR_DIM: int = 1858
    # Square size used for deterministic HOG dimension in the combined vector
    ML_HOG_SQUARE_SIZE: int = 64

    # ---------- Image Processing ----------
    IMAGE_MAX_SIZE: int = 1024

    # ---------- API ----------
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    DEBUG: bool = False

    # ---------- CORS ----------
    # Comma-separated origins, or "*" for all (disables credentials when "*")
    CORS_ORIGINS: str = "*"

    # ---------- Paths ----------
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DIR: Path = DATA_DIR / "processed"

    model_config = {
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
