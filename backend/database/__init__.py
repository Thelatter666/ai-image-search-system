"""
backend.database — PostgreSQL + pgvector 数据持久化与向量检索。
"""

from backend.database.connection import (
    SessionLocal,
    get_db,
    get_engine,
    get_session_local,
    init_db,
)
from backend.database.crud import (
    delete_image,
    get_all_images,
    get_image_by_id,
    insert_image_metadata,
    query_similar_images,
)
from backend.database.models import Base, Image

__all__ = [
    "get_db",
    "init_db",
    "SessionLocal",
    "get_engine",
    "get_session_local",
    "Image",
    "Base",
    "insert_image_metadata",
    "get_image_by_id",
    "get_all_images",
    "delete_image",
    "query_similar_images",
]
