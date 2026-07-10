"""
数据库连接、会话管理与初始化。

负责：
  - SQLAlchemy 引擎与会话工厂
  - pgvector 扩展注册
  - 表结构创建 (DDL)
  - 向量检索索引创建 (HNSW)
"""

from __future__ import annotations

import logging
from pathlib import Path

from config.settings import settings
from pgvector.psycopg2 import register_vector
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)

# Lazy-initialized; call init_db() first (typically in FastAPI lifespan).
_engine = None
_SessionLocal = None


def get_engine():
    """Return the SQLAlchemy engine (must call init_db() first)."""
    if _engine is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _engine


def get_session_local():
    """Return the sessionmaker factory (auto-initializes DB if needed)."""
    global _engine, _SessionLocal
    if _SessionLocal is None:
        init_db()
    return _SessionLocal


def SessionLocal():
    """Convenience accessor — returns a new session (auto-initializes DB if needed)."""
    return get_session_local()()


def get_db() -> Session:  # type: ignore[misc]
    """FastAPI 依赖注入 — 生成数据库会话，请求结束后自动关闭。"""
    db = get_session_local()()
    try:
        yield db
    finally:
        db.close()


def _register_vector_adapter() -> None:
    """为 psycopg2 注册 pgvector 适配器，使 numpy 数组可直接作为向量参数。"""
    eng = get_engine()
    with eng.connect() as conn:
        # SQLAlchemy 2.0: driver_connection 返回原生 psycopg2 connection
        raw_conn = conn.connection.driver_connection
        register_vector(raw_conn)


def init_db() -> None:
    """
    初始化数据库：
      0. 创建 SQLAlchemy 引擎与会话工厂（延迟初始化，避免模块导入时崩溃）
      1. 创建 pgvector 扩展（如不存在）
      2. 注册 numpy → vector 适配器
      3. 执行 Alembic 迁移（create-tables + indexes）
    """
    global _engine, _SessionLocal

    # 0. 创建引擎与会话工厂
    try:
        _engine = create_engine(
            settings.DATABASE_URL,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            echo=settings.DEBUG,
        )
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize database engine. Check DATABASE_URL: {exc}"
        ) from exc

    with _engine.connect() as conn:
        # 1. 启用 pgvector 扩展
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
        logger.info("pgvector extension enabled")

    # 2. 注册适配器（让 SQLAlchemy 能处理 numpy 数组 → vector）
    _register_vector_adapter()

    # 3. 执行 Alembic 迁移（自动创建表 + 索引）
    try:
        import alembic.command
        import alembic.config

        alembic_ini = Path(__file__).resolve().parent.parent.parent / "alembic.ini"
        if alembic_ini.exists():
            alembic_cfg = alembic.config.Config(str(alembic_ini))
            alembic_cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
            alembic.command.upgrade(alembic_cfg, "head")
            logger.info("Alembic migrations applied")
        else:
            _create_all_fallback()
    except ImportError:
        _create_all_fallback()


def _create_all_fallback() -> None:
    """Fallback: use SQLAlchemy create_all + manual index creation."""
    from backend.database.models import Base

    eng = get_engine()
    Base.metadata.create_all(bind=eng)
    logger.info("Database tables created (create_all fallback)")

    with eng.connect() as conn:
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_images_color_hog_vector
            ON images USING hnsw (color_hog_vector vector_cosine_ops)
        """))
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_images_deep_vector
            ON images USING hnsw (deep_vector vector_cosine_ops)
        """))
        conn.commit()
    logger.info("Vector indexes created (color_hog_vector + deep_vector HNSW)")
