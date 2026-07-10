"""
CRUD 工具函数 — 图像的增删改查 + 向量相似度检索。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.database.models import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 基础 CRUD
# ---------------------------------------------------------------------------

def insert_image_metadata(
    db: Session,
    *,
    filename: str,
    file_path: str,
    detected_objects: list[dict] | None = None,
    color_hog_vector: np.ndarray | list[float] | None = None,
    deep_vector: np.ndarray | list[float] | None = None,
) -> Image:
    """
    插入一条图像记录。

    Parameters
    ----------
    db : SQLAlchemy 会话。
    filename : 文件名。
    file_path : 文件路径。
    detected_objects : YOLO 检测结果 (JSON)。
    color_hog_vector : 传统 ML 特征向量 (1858-d)。
    deep_vector : 深度特征向量 (2048-d)。

    Returns
    -------
    Image
        插入后的 ORM 对象（含自动生成的 id）。
    """
    # 将 list 转为 numpy array（pgvector 适配器需要）
    if isinstance(color_hog_vector, list):
        color_hog_vector = np.array(color_hog_vector, dtype=np.float64)
    if isinstance(deep_vector, list):
        deep_vector = np.array(deep_vector, dtype=np.float64)

    image = Image(
        filename=filename,
        file_path=file_path,
        detected_objects=detected_objects or [],
        color_hog_vector=color_hog_vector,
        deep_vector=deep_vector,
    )
    db.add(image)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(image)
    logger.info("Inserted image: id=%d, filename=%s", image.id, filename)
    return image


def get_image_by_id(db: Session, image_id: int) -> Image | None:
    """根据 ID 查询图像记录。"""
    return db.query(Image).filter(Image.id == image_id).first()


def get_all_images(db: Session, limit: int = 100, offset: int = 0) -> list[Image]:
    """分页查询所有图像。limit 上限 500。"""
    limit = min(limit, 500)
    return db.query(Image).order_by(Image.id.desc()).offset(offset).limit(limit).all()


def delete_image(db: Session, image_id: int) -> bool:
    """删除指定图像记录及其物理文件。返回是否删除成功。"""
    image = get_image_by_id(db, image_id)
    if image is None:
        return False

    file_path = image.file_path

    # Delete physical file *before* committing the DB deletion so that
    # an orphaned DB row is easier to detect & repair than an orphaned file.
    if file_path:
        from pathlib import Path
        path = Path(file_path)
        if path.exists():
            try:
                path.unlink()
                logger.info("Deleted physical file: %s", file_path)
            except OSError as exc:
                logger.warning("Failed to delete physical file %s: %s", file_path, exc)
                # If we cannot remove the file, still delete the DB row —
                # the file path is stale regardless.
                pass

    # Now remove the database record
    db.delete(image)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    logger.info("Deleted image: id=%d", image_id)
    return True


_ALLOWED_UPDATE_FIELDS = frozenset({
    "filename", "file_path", "detected_objects", "color_hog_vector", "deep_vector",
})


def update_image(
    db: Session,
    image_id: int,
    **kwargs: Any,
) -> Image | None:
    """
    更新图像记录的指定字段。

    可更新的字段：filename, file_path, detected_objects,
    color_hog_vector, deep_vector。
    """
    image = get_image_by_id(db, image_id)
    if image is None:
        return None

    for key, value in kwargs.items():
        if key not in _ALLOWED_UPDATE_FIELDS:
            raise ValueError(f"Field '{key}' is not updatable. Allowed: {sorted(_ALLOWED_UPDATE_FIELDS)}")
        if key in ("color_hog_vector", "deep_vector") and isinstance(value, list):
            value = np.array(value, dtype=np.float64)
        setattr(image, key, value)

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(image)
    return image


# ---------------------------------------------------------------------------
# 向量相似度检索
# ---------------------------------------------------------------------------

def query_similar_images(
    db: Session,
    target_vector: np.ndarray | list[float],
    *,
    vector_type: str = "deep",
    metric: str = "cosine",
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    使用 pgvector 操作符进行向量 Top-K 近邻检索。

    Parameters
    ----------
    db : SQLAlchemy 会话。
    target_vector : 查询向量。
    vector_type : ``"deep"`` (ResNet 2048-d) 或 ``"color_hog"`` (ML 1858-d)。
    metric : ``"cosine"`` (``<=>`` 操作符) 或 ``"euclidean"`` (``<->`` 操作符)。
    top_k : 返回最近邻的数量。

    Returns
    -------
    list[dict]
        每项包含：id, filename, file_path, detected_objects, created_at,
        distance, similarity（仅 cosine 时计算）。
    """
    if vector_type not in ("deep", "color_hog"):
        raise ValueError(f"vector_type must be 'deep' or 'color_hog', got '{vector_type}'")
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"metric must be 'cosine' or 'euclidean', got '{metric}'")

    # Validate vector dimensions before hitting PostgreSQL
    from config.settings import settings as _settings
    expected_dim = _settings.DEEP_VECTOR_DIM if vector_type == "deep" else _settings.ML_VECTOR_DIM
    actual_dim = len(target_vector)
    if actual_dim != expected_dim:
        raise ValueError(
            f"Vector dimension mismatch for '{vector_type}': "
            f"expected {expected_dim}-d, got {actual_dim}-d"
        )

    # 选择向量和操作符
    column = "deep_vector" if vector_type == "deep" else "color_hog_vector"
    operator = "<=>" if metric == "cosine" else "<->"

    # 将目标向量转为 numpy array（pgvector 适配器处理）
    if isinstance(target_vector, list):
        target_vector = np.array(target_vector, dtype=np.float64)

    # 构造 SQL
    sql = text(f"""
        SELECT
            id, filename, file_path, detected_objects, created_at,
            {column} {operator} :target AS distance
        FROM images
        WHERE {column} IS NOT NULL
        ORDER BY distance ASC
        LIMIT :top_k
    """)

    results = db.execute(sql, {"target": target_vector, "top_k": top_k}).fetchall()

    output = []
    for row in results:
        item = {
            "id": row.id,
            "filename": row.filename,
            "file_path": row.file_path,
            "detected_objects": row.detected_objects,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "distance": float(row.distance),
        }
        # cosine distance → similarity
        if metric == "cosine":
            item["similarity"] = 1.0 - float(row.distance)
        output.append(item)

    logger.debug(
        "query_similar_images: type=%s, metric=%s, top_k=%d → %d results",
        vector_type, metric, top_k, len(output),
    )
    return output
