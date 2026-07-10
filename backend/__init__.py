"""
backend — FastAPI 应用入口。

主应用: backend.main:app
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

数据库层: backend.database
    models / crud / connection — pgvector + SQLAlchemy ORM
"""
