"""
.. deprecated::
    This module is **unused** and kept for reference only.
    All vector search is performed via ``backend.database.crud.query_similar_images()``
    using raw SQL with pgvector operators (<=> for cosine, <-> for euclidean).
    The ``create_table_sql`` method references a schema that conflicts with the
    active ``images`` table — do NOT use it.

Vector similarity search using pgvector.

Stores image embeddings in PostgreSQL and supports:
- Exact L2 / cosine / inner-product search
- Filtered search (by tags, object classes, metadata)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result."""
    image_id: int
    file_path: str
    distance: float
    metadata: dict[str, Any]


class VectorSearchEngine:
    """
    Wraps pgvector queries.

    NOTE: The actual DB connection is injected by the backend service layer.
    This class only knows how to build & run queries.
    """

    def __init__(self, embedding_dim: int = 2048, metric: str = "cosine") -> None:
        self.embedding_dim = embedding_dim
        self.metric = metric  # "cosine" | "l2" | "ip"
        self._operator = {
            "cosine": "<=>",
            "l2":     "<->",
            "ip":     "<#>",
        }.get(metric, "<=>")
        logger.info("VectorSearchEngine ready: dim=%d, metric=%s", embedding_dim, metric)

    def build_search_query(
        self,
        table: str = "image_embeddings",
        limit: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> tuple[str, list[Any]]:
        """
        Build a SQL query for nearest-neighbour search.

        Parameters
        ----------
        table : Target table (must have ``embedding vector(dim)`` column).
        limit : Max results.
        filters : Optional WHERE clause key-value pairs.

        Returns
        -------
        (query_template, params) — pass ``embedding`` as the first parameter.
        """
        where_parts: list[str] = []
        params: list[Any] = []

        if filters:
            for key, value in filters.items():
                where_parts.append(f"{key} = %s")
                params.append(value)

        where_clause = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""

        sql = f"""
            SELECT id, file_path,
                   embedding {self._operator} %s::vector AS distance
            FROM {table}
            {where_clause}
            ORDER BY distance ASC
            LIMIT %s
        """
        params.insert(0, None)  # placeholder for the query embedding
        params.append(limit)
        return sql.strip(), params

    def search(self, embedding: np.ndarray, **kwargs: Any) -> list[SearchResult]:
        """
        Execute a search. Subclass or monkey-patch to provide a real DB cursor.
        This base implementation raises — the backend overrides with a live connection.
        """
        raise NotImplementedError("VectorSearchEngine.search must be wired to a DB connection")

    @staticmethod
    def create_table_sql(table: str = "image_embeddings", dim: int = 2048) -> str:
        """DDL to create the embeddings table with pgvector extension."""
        return f"""
            CREATE EXTENSION IF NOT EXISTS vector;

            CREATE TABLE IF NOT EXISTS {table} (
                id          SERIAL PRIMARY KEY,
                file_path   TEXT NOT NULL,
                embedding   vector({dim}) NOT NULL,
                tags        TEXT[],
                objects     TEXT[],
                created_at  TIMESTAMPTZ DEFAULT now()
            );

            CREATE INDEX IF NOT EXISTS idx_{table}_embedding
                ON {table} USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
        """


__all__ = ["VectorSearchEngine", "SearchResult"]
