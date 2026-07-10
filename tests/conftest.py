"""
Shared test fixtures — ensure database and models are initialized before API tests.
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session", autouse=True)
def _init_database():
    """Auto-initialize the database engine so that ``SessionLocal()`` works
    in tests that don't go through the FastAPI lifespan."""
    from backend.database.connection import init_db
    init_db()
