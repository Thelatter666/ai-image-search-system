"""
SQLAlchemy ORM 模型 — images 表。

包含：
  - 基础元数据 (id, filename, file_path, detected_objects, created_at)
  - 向量字段 (color_hog_vector, deep_vector) — 使用 pgvector Vector 类型
"""

from __future__ import annotations

from datetime import datetime, timezone

from config.settings import settings
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Image(Base):
    """图像记录 — 元数据 + 特征向量。"""
    __tablename__ = "images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False, index=True)
    file_path = Column(Text, nullable=False)
    detected_objects = Column(JSONB, default=list)  # YOLO 检测结果列表
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    # 向量字段（pgvector）
    # 传统 ML 特征：颜色直方图 (94) + HOG 64×64 (1764) = 1858 维
    color_hog_vector = Column(Vector(settings.ML_VECTOR_DIM), nullable=True)
    # 深度学习特征：ResNet-50 = 2048 维
    deep_vector = Column(Vector(settings.DEEP_VECTOR_DIM), nullable=True)

    def __repr__(self) -> str:
        return f"<Image id={self.id} filename={self.filename!r}>"

    def to_summary_dict(self) -> dict:
        """转换为摘要字典（不含向量字段，用于 API 响应）。"""
        return {
            "id": self.id,
            "filename": self.filename,
            "file_path": self.file_path,
            "detected_objects": self.detected_objects,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    # Backward-compatible alias
    to_dict = to_summary_dict
