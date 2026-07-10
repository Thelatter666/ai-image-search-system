"""
AI Image Search System — FastAPI 主入口

API 接口:
    POST /api/upload        — 上传图片，YOLO 检测 + 特征提取，存入 PostgreSQL
    GET  /api/search        — 根据图片 ID + 方法 (ml/dl) 搜索 Top-5 相似图片
    POST /api/search/by-image — 上传图片直接搜索相似图片（无需先入库）
    GET  /health            — 健康检查

启动方式:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

# ---- SSL 证书修复 (macOS Python 可能缺少根证书) ----
from config.ssl_fix import fix_ssl_certificates

fix_ssl_certificates()

from config.settings import BASE_DIR, settings
from core.dl_engine import DLEngine
from core.ml_engine import MLEngine
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import text

from backend.database.connection import SessionLocal, init_db
from backend.database.crud import get_image_by_id, insert_image_metadata, query_similar_images

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
STORAGE_DIR: Path = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# 上传文件大小限制 (50 MB)
MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024


async def _read_upload_safely(file: UploadFile, max_bytes: int) -> bytes:
    """Stream-read an upload file in chunks, enforcing a strict size limit.

    Unlike ``await file.read()`` this **never** buffers more than *max_bytes*
    in memory.  Returns the complete file body, or raises HTTPException(413).
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(64 * 1024)  # 64 KiB chunks
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"文件过大 (最大允许 {max_bytes // (1024 * 1024)} MB)",
            )
        chunks.append(chunk)
    return b"".join(chunks)

# ---------------------------------------------------------------------------
# Engine singletons（lifespan 中预加载；支持按需加载以兼容测试环境）
# ---------------------------------------------------------------------------
_ml_engine: MLEngine | None = None
_dl_engine: DLEngine | None = None
_engine_lock = __import__("threading").Lock()


def _ensure_ml_engine() -> MLEngine:
    """Return the MLEngine singleton, loading it if necessary (thread-safe)."""
    global _ml_engine
    if _ml_engine is None:
        with _engine_lock:
            if _ml_engine is None:
                logger.info("🔧 按需加载 MLEngine（传统特征: HSV + HOG）…")
                _ml_engine = MLEngine()
    return _ml_engine


def _ensure_dl_engine() -> DLEngine:
    """Return the DLEngine singleton, loading it if necessary (thread-safe)."""
    global _dl_engine
    if _dl_engine is None:
        with _engine_lock:
            if _dl_engine is None:
                logger.info("🔧 按需加载 DLEngine（YOLO + ResNet-50）…")
                _dl_engine = DLEngine()
    return _dl_engine


def _cleanup_orphaned_files() -> None:
    """Remove files in STORAGE_DIR that have no corresponding database record."""
    db = SessionLocal()
    try:
        from backend.database.crud import get_all_images

        # Collect all DB-tracked file paths
        db_files = {img.file_path for img in get_all_images(db, limit=10000) if img.file_path}

        # Scan storage dir for orphaned files
        orphaned = 0
        for f in STORAGE_DIR.iterdir():
            if f.is_file() and str(f) not in db_files:
                try:
                    f.unlink()
                    orphaned += 1
                    logger.info("🧹 清理孤儿文件: %s", f.name)
                except OSError as exc:
                    logger.warning("无法删除孤儿文件 %s: %s", f.name, exc)

        if orphaned > 0:
            logger.info("✅ 清理了 %d 个孤儿文件", orphaned)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# App lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动: 初始化 DB, 在后台线程加载模型  |  关闭: 清理资源"""
    global _ml_engine, _dl_engine

    logger.info("🚀 AI Image Search System 启动中 …")
    init_db()
    logger.info("✅ 数据库就绪 (pgvector + HNSW 索引)")

    # 清理孤儿文件（磁盘有但 DB 无记录）
    _cleanup_orphaned_files()

    # 在后台线程加载模型，避免阻塞事件循环
    import asyncio
    loop = asyncio.get_running_loop()
    logger.info("🔧 加载 MLEngine（传统特征: HSV + HOG）…")
    _ml_engine = await loop.run_in_executor(None, MLEngine)
    logger.info("🔧 加载 DLEngine（YOLO + ResNet-50）…")
    _dl_engine = await loop.run_in_executor(None, DLEngine)
    logger.info("✅ 所有模型加载完成")

    yield

    logger.info("👋 服务关闭 …")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Image Search System",
    description="图像识别 + 向量检索 — ResNet · YOLO · pgvector",
    version="0.1.0",
    lifespan=lifespan,
)

# ---- Rate limiter ----
limiter = Limiter(key_func=get_remote_address, default_limits=["100/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

# ---- CORS 跨域支持 ----
# 生产环境请通过 .env 的 CORS_ORIGINS 限制来源，避免 allow_origins=["*"] 与
# allow_credentials=True 同时出现导致浏览器拒绝携带凭据的请求。
_cors_origins = [origin.strip() for origin in (settings.CORS_ORIGINS or "*").split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- 静态文件挂载 ----
FRONTEND_DIR = BASE_DIR / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")


# ===================================================================
# GET / — 前端页面
# ===================================================================
@app.get("/", response_class=HTMLResponse, tags=["ui"])
async def index() -> str:
    """返回前端主页面"""
    index_path = FRONTEND_DIR / "templates" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="前端页面未找到")
    return index_path.read_text(encoding="utf-8")


# ===================================================================
# GET /health
# ===================================================================
@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str]:
    """健康检查（包含数据库连接探活）。"""
    db_ok = False
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        logger.warning("健康检查数据库连接失败: %s", exc)
    finally:
        db.close()

    status = "ok" if db_ok else "degraded"
    return {"status": status, "version": app.version, "database": "ok" if db_ok else "error"}


# ===================================================================
# POST /api/upload
# ===================================================================
@app.post("/api/upload", tags=["images"])
async def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    上传图片并完成全流程处理：

    1. 保存原图到 ``storage/`` 目录
    2. YOLOv8 目标检测 → 标签 + 置信度 + 边界框
    3. 提取传统特征向量 (HSV 直方图 + HOG, 1858-d)
    4. 提取深度特征向量 (ResNet-50, 2048-d)
    5. 将元数据与向量写入 PostgreSQL (pgvector)
    6. 返回图片 ID、检测结果、分类概要
    """
    # ---- 校验文件类型 ----
    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="只允许上传图片文件")

    # ---- 流式读取文件内容（严格控制内存上限） ----
    content = await _read_upload_safely(file, MAX_UPLOAD_SIZE_BYTES)

    # ---- 用 PIL 验证是否为真实图片 ----
    try:
        PILImage.open(io.BytesIO(content)).verify()
    except Exception:
        raise HTTPException(status_code=400, detail="无效的图片文件") from None

    # ---- 保存到 storage/ ----
    ext = Path(file.filename).suffix if file.filename else ".jpg"
    save_name = f"{uuid.uuid4().hex}{ext}"
    save_path = STORAGE_DIR / save_name

    try:
        save_path.write_bytes(content)
        logger.info("📁 已保存: %s (%d bytes)", save_name, len(content))

        # ---- YOLO 目标检测 ----
        dl = _ensure_dl_engine()
        detections = dl.detect_objects(str(save_path))

        detected_objects = [
            {
                "label": d["label"],
                "confidence": d["confidence"],
                "bbox": d["bbox"],
            }
            for d in detections
        ]

        # ---- 特征提取 ----
        ml = _ensure_ml_engine()
        color_hog_vector = ml.extract_traditional_vector(str(save_path))

        deep_vector = dl.extract_deep_features(str(save_path))

        # ---- 写入数据库 ----
        db = SessionLocal()
        try:
            image = insert_image_metadata(
                db,
                filename=save_name,
                file_path=str(save_path),
                detected_objects=detected_objects,
                color_hog_vector=color_hog_vector,
                deep_vector=deep_vector,
            )
            image_id: int = image.id
        finally:
            db.close()

        logger.info("✅ 入库成功: id=%d, 检测对象=%d", image_id, len(detections))

        return {
            "image_id": image_id,
            "filename": save_name,
            "file_path": str(save_path),
            "size_bytes": len(content),
            "detections": detected_objects,
            "detection_count": len(detections),
            "classification": {
                "primary_objects": sorted({d["label"] for d in detections}),
                "feature_dimensions": {
                    "color_hog": len(color_hog_vector),
                    "deep": len(deep_vector),
                },
            },
            "status": "indexed",
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("❌ 上传处理失败")
        # 清理已保存的文件
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(status_code=500, detail="图片处理失败，请稍后重试") from exc


# ===================================================================
# POST /api/upload/batch — 批量上传
# ===================================================================
@app.post("/api/upload/batch", tags=["images"])
async def upload_images_batch(
    files: list[UploadFile] = File(..., description="批量上传图片文件 (最多 50 张)"),
) -> dict[str, Any]:
    """
    批量上传图片，每张图片完成 YOLO 检测 + 特征提取 + 入库。

    返回每张图片的处理结果（成功/失败分开统计）。
    """
    MAX_FILES = 50
    if len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"单次最多上传 {MAX_FILES} 张图片",
        )

    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一张图片")

    dl = _ensure_dl_engine()
    ml = _ensure_ml_engine()

    success_items: list[dict[str, Any]] = []
    error_items: list[dict[str, Any]] = []

    for idx, file in enumerate(files):
        file_label = file.filename or f"file_{idx}"
        try:
            # ---- 校验文件类型 ----
            content_type = file.content_type or ""
            if not content_type.startswith("image/"):
                error_items.append({"filename": file_label, "error": "非图片文件"})
                continue

            # ---- 流式读取 ----
            content = await _read_upload_safely(file, MAX_UPLOAD_SIZE_BYTES)

            # ---- 验证图片 ----
            try:
                PILImage.open(io.BytesIO(content)).verify()
            except Exception:
                error_items.append({"filename": file_label, "error": "无效的图片文件"})
                continue

            # ---- 保存文件 ----
            ext = Path(file.filename).suffix if file.filename else ".jpg"
            save_name = f"{uuid.uuid4().hex}{ext}"
            save_path = STORAGE_DIR / save_name
            save_path.write_bytes(content)
            file_saved = True

            # ---- YOLO 检测 + 特征提取 + 入库 ----
            try:
                detections = dl.detect_objects(str(save_path))
                detected_objects = [
                    {"label": d["label"], "confidence": d["confidence"], "bbox": d["bbox"]}
                    for d in detections
                ]

                color_hog_vector = ml.extract_traditional_vector(str(save_path))
                deep_vector = dl.extract_deep_features(str(save_path))

                db = SessionLocal()
                try:
                    image = insert_image_metadata(
                        db,
                        filename=save_name,
                        file_path=str(save_path),
                        detected_objects=detected_objects,
                        color_hog_vector=color_hog_vector,
                        deep_vector=deep_vector,
                    )
                    image_id = image.id
                finally:
                    db.close()

                success_items.append({
                    "image_id": image_id,
                    "filename": save_name,
                    "original_name": file_label,
                    "detection_count": len(detections),
                    "detected_objects": sorted({d["label"] for d in detections}),
                })
                logger.info("📦 [%d/%d] 批量上传成功: %s (id=%d)", idx + 1, len(files), save_name, image_id)

            except Exception:
                # 处理失败 — 清理已保存的文件
                if file_saved and save_path.exists():
                    save_path.unlink()
                raise

        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("📦 [%d/%d] 批量上传失败: %s — %s", idx + 1, len(files), file_label, exc)
            error_items.append({"filename": file_label, "error": str(exc)})

    return {
        "total": len(files),
        "success_count": len(success_items),
        "error_count": len(error_items),
        "success": success_items,
        "errors": error_items,
        "status": "complete",
    }


# ===================================================================
# Search helpers
# ===================================================================


def _single_search(
    db: Session,
    target_vector: Any,
    vector_type: str,
    exclude_id: int,
    top_k: int,
) -> list[dict[str, Any]]:
    """执行单向量检索（ML 或 DL）。"""
    results = query_similar_images(
        db, target_vector, vector_type=vector_type, metric="cosine", top_k=top_k + 1,
    )
    filtered = [r for r in results if r["id"] != exclude_id][:top_k]
    return [
        {
            "image_id": r["id"],
            "filename": r["filename"],
            "similarity": round(r.get("similarity", 0.0), 4),
            "distance": round(r["distance"], 4),
            "detected_objects": r.get("detected_objects", []),
        }
        for r in filtered
    ]


def _fusion_search(
    db: Session,
    target: Any,
    exclude_id: int,
    top_k: int,
) -> list[dict[str, Any]]:
    """融合检索：结合 ML 和 DL 的结果，加权合并后返回 Top-K。"""
    ml_results_raw: list[dict[str, Any]] = []
    dl_results_raw: list[dict[str, Any]] = []

    # ML search
    if target.color_hog_vector is not None:
        ml_results_raw = [
            r for r in query_similar_images(
                db, target.color_hog_vector, vector_type="color_hog",
                metric="cosine", top_k=top_k * 2,
            )
            if r["id"] != exclude_id
        ]

    # DL search
    if target.deep_vector is not None:
        dl_results_raw = [
            r for r in query_similar_images(
                db, target.deep_vector, vector_type="deep",
                metric="cosine", top_k=top_k * 2,
            )
            if r["id"] != exclude_id
        ]

    return _fuse_results(ml_results_raw, dl_results_raw, top_k)


# ---------------------------------------------------------------------------
# Fusion helpers
# ---------------------------------------------------------------------------

# Default fusion weights (configurable via env in the future)
_ML_WEIGHT = 0.4
_DL_WEIGHT = 0.6


def _fusion_search_from_vectors(
    db: Session,
    ml_vector: Any,
    dl_vector: Any,
    top_k: int,
) -> list[dict[str, Any]]:
    """融合检索（通用版本）：从原始向量出发进行 ML + DL 双路检索并融合。

    用于 search-by-image 等无 DB 记录的场景。
    """
    ml_raw = query_similar_images(
        db, ml_vector, vector_type="color_hog", metric="cosine", top_k=top_k * 2,
    )
    dl_raw = query_similar_images(
        db, dl_vector, vector_type="deep", metric="cosine", top_k=top_k * 2,
    )
    return _fuse_results(ml_raw, dl_raw, top_k)


def _fuse_results(
    ml_results: list[dict[str, Any]],
    dl_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Weighted fusion of ML and DL search results → sorted Top-K list."""
    fused: dict[int, dict[str, Any]] = {}
    for r in ml_results:
        fused[r["id"]] = {"data": r, "ml": r.get("similarity", 0.0), "dl": 0.0}
    for r in dl_results:
        if r["id"] in fused:
            fused[r["id"]]["dl"] = r.get("similarity", 0.0)
        else:
            fused[r["id"]] = {"data": r, "ml": 0.0, "dl": r.get("similarity", 0.0)}

    merged = sorted(
        fused.values(),
        key=lambda x: x["ml"] * _ML_WEIGHT + x["dl"] * _DL_WEIGHT,
        reverse=True,
    )[:top_k]

    return [
        {
            "image_id": r["data"]["id"],
            "filename": r["data"]["filename"],
            "similarity": round(r["ml"] * _ML_WEIGHT + r["dl"] * _DL_WEIGHT, 4),
            "fusion_score": round(r["ml"] * _ML_WEIGHT + r["dl"] * _DL_WEIGHT, 4),
            "detected_objects": r["data"].get("detected_objects", []),
        }
        for r in merged
    ]


# ===================================================================
# GET /api/search
# ===================================================================
@app.get("/api/search", tags=["search"])
async def search_similar(
    image_id: int = Query(..., description="目标图片 ID"),
    method: str = Query("dl", description="检索方法: ml (传统特征) 或 dl (深度特征)"),
    top_k: int = Query(5, ge=1, le=50, description="返回结果数量"),
) -> dict[str, Any]:
    """
    根据已入库图片的 ID 搜索最相似的图片：

    1. 从数据库读取目标图片的特征向量
    2. 使用 pgvector 余弦距离 (<=>) 查询 Top-K 近邻
    3. 排除自身后返回结果，含相似度得分

    - **method=ml** → 使用传统特征 (color histogram + HOG, 1858-d)
    - **method=dl** → 使用深度特征 (ResNet-50, 2048-d)
    """
    # ---- 参数校验 ----
    if method not in ("ml", "dl", "both"):
        raise HTTPException(
            status_code=400,
            detail="method 参数必须为 'ml'（传统特征）、'dl'（深度特征）或 'both'（融合检索）",
        )

    db = SessionLocal()
    try:
        # ---- 获取目标图片 ----
        target = get_image_by_id(db, image_id)
        if target is None:
            raise HTTPException(status_code=404, detail=f"图片不存在: id={image_id}")

        if method == "both":
            similar_images = _fusion_search(db, target, image_id, top_k)
        else:
            vector_type = "color_hog" if method == "ml" else "deep"
            target_vector = target.color_hog_vector if method == "ml" else target.deep_vector
            if target_vector is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"图片 id={image_id} 没有 {method.upper()} 特征向量。请重新上传该图片，或使用另一种检索方法。",
                )
            similar_images = _single_search(db, target_vector, vector_type, image_id, top_k)

        return {
            "query": {
                "image_id": image_id,
                "filename": target.filename,
                "method": method,
            },
            "results": similar_images,
            "total": len(similar_images),
        }

    finally:
        db.close()


# ===================================================================
# POST /api/search/by-image — 上传图片直接搜索（无需先入库）
# ===================================================================
@app.post("/api/search/by-image", tags=["search"])
async def search_by_image(
    file: UploadFile = File(...),
    method: str = Form("dl", description="检索方法: ml 或 dl"),
    top_k: int = Form(5, ge=1, le=50, description="返回结果数量"),
) -> dict[str, Any]:
    """
    上传一张图片，直接搜索数据库中与之最相似的图片：

    1. 保存临时文件
    2. 根据 method 提取对应特征向量 (ml=1858-d / dl=2048-d)
    3. pgvector 相似度检索 → Top-K 结果
    4. 清理临时文件，返回结果

    查询图片**不会**被存入数据库。
    """
    # ---- 参数校验 ----
    if method not in ("ml", "dl", "both"):
        raise HTTPException(
            status_code=400,
            detail="method 参数必须为 'ml'（传统特征）、'dl'（深度特征）或 'both'（融合检索）",
        )
    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="只允许上传图片文件")

    # ---- 流式读取并校验文件大小 ----
    content = await _read_upload_safely(file, MAX_UPLOAD_SIZE_BYTES)

    # ---- 用 PIL 验证是否为真实图片 ----
    try:
        PILImage.open(io.BytesIO(content)).verify()
    except Exception:
        raise HTTPException(status_code=400, detail="无效的图片文件") from None

    # ---- 保存临时文件 ----
    ext = Path(file.filename).suffix if file.filename else ".jpg"
    tmp_name = f"_search_{uuid.uuid4().hex}{ext}"
    tmp_path = STORAGE_DIR / tmp_name

    try:
        tmp_path.write_bytes(content)
        logger.info("📁 临时查询文件: %s (%d bytes)", tmp_name, len(content))

        # ---- YOLO 目标检测 ----
        dl = _ensure_dl_engine()
        detections = dl.detect_objects(str(tmp_path))
        query_detections = [
            {
                "label": d["label"],
                "confidence": d["confidence"],
                "bbox": d["bbox"],
            }
            for d in detections
        ]
        logger.info("🔍 查询图片检测到 %d 个目标", len(detections))

        # ---- 提取特征向量 ----
        if method == "ml":
            ml = _ensure_ml_engine()
            query_vector = ml.extract_traditional_vector(str(tmp_path))
            vector_type = "color_hog"
        elif method == "dl":
            query_vector = dl.extract_deep_features(str(tmp_path))
            vector_type = "deep"
        else:
            # method == "both" — 提取双向量并通过统一 helper 融合
            ml = _ensure_ml_engine()
            ml_vector = ml.extract_traditional_vector(str(tmp_path))
            dl_vector = dl.extract_deep_features(str(tmp_path))

            db = SessionLocal()
            try:
                similar_images = _fusion_search_from_vectors(
                    db, ml_vector, dl_vector, top_k,
                )
            finally:
                db.close()

            return {
                "query": {
                    "filename": file.filename,
                    "method": method,
                    "vector_dim": f"{ml_vector.shape[0]}/{dl_vector.shape[0]}",
                    "detections": query_detections,
                    "detection_count": len(query_detections),
                },
                "results": similar_images,
                "total": len(similar_images),
            }

        # ---- pgvector 相似度检索 ----
        db = SessionLocal()
        try:
            results = query_similar_images(
                db,
                query_vector,
                vector_type=vector_type,
                metric="cosine",
                top_k=top_k,
            )
        finally:
            db.close()

        # ---- 组装结果 ----
        similar_images: list[dict[str, Any]] = []
        for r in results:
            similar_images.append({
                "image_id": r["id"],
                "filename": r["filename"],
                "similarity": round(r.get("similarity", 0.0), 4),
                "distance": round(r["distance"], 4),
                "detected_objects": r.get("detected_objects", []),
            })

        return {
            "query": {
                "filename": file.filename,
                "method": method,
                "vector_type": vector_type,
                "vector_dim": len(query_vector),
                "detections": query_detections,
                "detection_count": len(query_detections),
            },
            "results": similar_images,
            "total": len(similar_images),
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("❌ 以图搜图失败")
        raise HTTPException(status_code=500, detail="搜索失败，请稍后重试") from exc
    finally:
        # ---- 清理临时文件 ----
        if tmp_path.exists():
            tmp_path.unlink()
            logger.debug("🗑 已清理临时文件: %s", tmp_name)


# ===================================================================
# Image management — GET /api/images  GET /api/images/{id}  DELETE /api/images/{id}
# ===================================================================

@app.get("/api/images", tags=["images"])
async def list_images(
    limit: int = Query(20, ge=1, le=100, description="每页数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
) -> dict[str, Any]:
    """分页获取已入库图片列表（不返回向量字段）。"""
    db = SessionLocal()
    try:
        from backend.database.crud import get_all_images
        images = get_all_images(db, limit=limit, offset=offset)
        items = []
        for img in images:
            items.append({
                "id": img.id,
                "filename": img.filename,
                "detection_count": len(img.detected_objects or []),
                "has_color_hog": img.color_hog_vector is not None,
                "has_deep": img.deep_vector is not None,
                "created_at": img.created_at.isoformat() if img.created_at else None,
            })
        return {"items": items, "count": len(items), "limit": limit, "offset": offset}
    finally:
        db.close()


@app.get("/api/images/{image_id}", tags=["images"])
async def get_image_detail(image_id: int) -> dict[str, Any]:
    """获取单张图片的详细信息（含检测对象，不含向量）。"""
    db = SessionLocal()
    try:
        img = get_image_by_id(db, image_id)
        if img is None:
            raise HTTPException(status_code=404, detail=f"图片不存在: id={image_id}")
        return {
            "id": img.id,
            "filename": img.filename,
            "file_path": img.file_path,
            "detected_objects": img.detected_objects or [],
            "detection_count": len(img.detected_objects or []),
            "has_color_hog": img.color_hog_vector is not None,
            "has_deep": img.deep_vector is not None,
            "created_at": img.created_at.isoformat() if img.created_at else None,
        }
    finally:
        db.close()


@app.delete("/api/images/{image_id}", tags=["images"])
async def delete_image_endpoint(image_id: int) -> dict[str, str]:
    """删除指定图片（数据库记录 + 物理文件）。"""
    from backend.database.crud import delete_image as crud_delete_image

    db = SessionLocal()
    try:
        ok = crud_delete_image(db, image_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"图片不存在: id={image_id}")
        return {"status": "deleted", "image_id": image_id}
    finally:
        db.close()


# ===================================================================
# 全局异常处理
# ===================================================================
@app.exception_handler(FileNotFoundError)
async def _file_not_found(_req: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _value_error(_req: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})
