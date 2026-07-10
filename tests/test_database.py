"""
数据库集成测试 — 需要本地运行的 PostgreSQL + pgvector。

运行方式：
  1. 确保 PostgreSQL 16 + pgvector 已启动
  2. 数据库 URL 使用 settings.DATABASE_URL（默认 localhost:5432）
  3. .venv/bin/pytest tests/test_database.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from backend.database import (
    SessionLocal,
    delete_image,
    get_all_images,
    get_image_by_id,
    init_db,
    insert_image_metadata,
    query_similar_images,
)
from core.dl_engine import DLEngine
from core.ml_engine import MLEngine
from PIL import Image as PILImage

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def db_session():
    """创建模块级数据库会话，测试结束后回滚。"""
    # 初始化数据库（创建表 + 索引）
    init_db()
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture(scope="module")
def test_images(tmp_path_factory) -> list[Path]:
    """生成测试图片。"""
    tmp = tmp_path_factory.mktemp("db_test")
    paths = []
    rng = np.random.default_rng(seed=999)
    for i in range(3):
        arr = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
        path = tmp / f"test_db_{i}.png"
        PILImage.fromarray(arr).save(str(path))
        paths.append(path)
    return paths


@pytest.fixture(scope="module")
def ml_engine() -> MLEngine:
    return MLEngine()


@pytest.fixture(scope="module")
def dl_engine() -> DLEngine:
    # 用非预训练权重避免下载
    return DLEngine(device="cpu", pretrained=False, lazy_load=True)


# ===================================================================
# 1. 基础 CRUD
# ===================================================================

class TestCRUD:

    def test_insert_minimal(self, db_session):
        """插入一条仅含元数据的记录。"""
        img = insert_image_metadata(
            db_session,
            filename="minimal.png",
            file_path="/tmp/minimal.png",
        )
        assert img.id is not None
        assert img.filename == "minimal.png"
        assert img.detected_objects == []

    def test_insert_with_detections(self, db_session):
        """插入含 YOLO 检测结果的记录。"""
        detections = [
            {"label": "person", "confidence": 0.95, "bbox": [10, 20, 100, 200]},
            {"label": "car", "confidence": 0.88, "bbox": [150, 100, 400, 350]},
        ]
        img = insert_image_metadata(
            db_session,
            filename="detected.png",
            file_path="/tmp/detected.png",
            detected_objects=detections,
        )
        assert len(img.detected_objects) == 2
        assert img.detected_objects[0]["label"] == "person"

    def test_get_by_id(self, db_session):
        """根据 ID 查询。"""
        img = insert_image_metadata(
            db_session, filename="getme.png", file_path="/tmp/getme.png"
        )
        found = get_image_by_id(db_session, img.id)
        assert found is not None
        assert found.filename == "getme.png"

    def test_get_all(self, db_session):
        """分页查询所有图像。"""
        images = get_all_images(db_session, limit=10)
        assert len(images) >= 1

    def test_update(self, db_session):
        """更新记录。"""
        img = insert_image_metadata(
            db_session, filename="update_me.png", file_path="/tmp/old.png"
        )
        from backend.database.crud import update_image
        updated = update_image(db_session, img.id, file_path="/tmp/new.png")
        assert updated.file_path == "/tmp/new.png"

    def test_delete(self, db_session):
        """删除记录。"""
        img = insert_image_metadata(
            db_session, filename="delete_me.png", file_path="/tmp/del.png"
        )
        ok = delete_image(db_session, img.id)
        assert ok is True
        assert get_image_by_id(db_session, img.id) is None

    def test_delete_with_physical_file(self, db_session, tmp_path):
        """删除记录时应同时删除物理文件。"""
        # 创建临时文件
        test_file = tmp_path / "delete_test.png"
        test_file.write_bytes(b"test image data")
        assert test_file.exists()

        # 插入记录
        img = insert_image_metadata(
            db_session,
            filename="delete_test.png",
            file_path=str(test_file),
        )

        # 删除记录
        ok = delete_image(db_session, img.id)
        assert ok is True

        # 验证物理文件也被删除
        assert not test_file.exists()


# ===================================================================
# 2. 向量插入与检索
# ===================================================================

class TestVectorOperations:

    def test_insert_with_vectors(self, db_session, test_images, ml_engine, dl_engine):
        """插入含完整特征向量的记录。"""
        for i, path in enumerate(test_images):
            # 提取特征
            color_hog = ml_engine.extract_traditional_vector(path)
            deep_feat = dl_engine.extract_deep_features(path)

            # 验证维度
            assert color_hog.shape[0] == 1858, f"Expected 1858, got {color_hog.shape[0]}"
            assert deep_feat.shape[0] == 2048

            # 插入数据库
            img = insert_image_metadata(
                db_session,
                filename=f"vector_test_{i}.png",
                file_path=str(path),
                color_hog_vector=color_hog,
                deep_vector=deep_feat,
            )
            assert img.id is not None

    def test_query_similar_deep(self, db_session, test_images, dl_engine):
        """使用深度特征进行 Top-K 检索。"""
        # 用第一张图片的特征作为查询
        query_vec = dl_engine.extract_deep_features(test_images[0])
        results = query_similar_images(
            db_session,
            query_vec,
            vector_type="deep",
            metric="cosine",
            top_k=3,
        )

        assert len(results) >= 1
        # 第一个结果应该是查询图本身（距离 = 0）
        assert results[0]["distance"] < 0.01
        assert "similarity" in results[0]

    def test_query_similar_color_hog(self, db_session, test_images, ml_engine):
        """使用传统 ML 特征进行检索。"""
        query_vec = ml_engine.extract_traditional_vector(test_images[0])
        results = query_similar_images(
            db_session,
            query_vec,
            vector_type="color_hog",
            metric="cosine",
            top_k=3,
        )
        assert len(results) >= 1
        assert results[0]["distance"] < 0.01

    def test_query_euclidean(self, db_session, test_images, dl_engine):
        """使用欧氏距离检索。"""
        query_vec = dl_engine.extract_deep_features(test_images[0])
        results = query_similar_images(
            db_session,
            query_vec,
            vector_type="deep",
            metric="euclidean",
            top_k=2,
        )
        assert len(results) >= 1
        # 欧氏距离无 similarity 字段
        assert "similarity" not in results[0]

    def test_query_different_images(self, db_session, test_images, dl_engine):
        """查询第二张图，结果应包含第一张（距离较大）。"""
        query_vec = dl_engine.extract_deep_features(test_images[1])
        results = query_similar_images(
            db_session,
            query_vec,
            vector_type="deep",
            top_k=5,
        )
        # 至少有一张不同图
        filenames = [r["filename"] for r in results]
        assert "vector_test_0.png" in filenames or "vector_test_2.png" in filenames
