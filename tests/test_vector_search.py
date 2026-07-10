"""
Test vector search engine — query building, DDL generation.
"""

import numpy as np
import pytest
from core.search import SearchResult, VectorSearchEngine


class TestVectorSearchEngine:
    """Test the VectorSearchEngine query builder."""

    def test_init_defaults(self):
        engine = VectorSearchEngine()
        assert engine.embedding_dim == 2048
        assert engine.metric == "cosine"

    def test_init_custom_metric(self):
        engine = VectorSearchEngine(embedding_dim=512, metric="l2")
        assert engine.embedding_dim == 512
        assert engine._operator == "<->"

    def test_build_search_query_no_filters(self):
        engine = VectorSearchEngine()
        sql, params = engine.build_search_query()

        assert "SELECT" in sql
        assert "embedding" in sql
        assert "<=>" in sql
        assert "LIMIT" in sql
        assert params[-1] == 20  # default limit

    def test_build_search_query_with_filters(self):
        engine = VectorSearchEngine()
        sql, params = engine.build_search_query(filters={"tags": "cat"})

        assert "WHERE" in sql
        assert "tags = %s" in sql

    def test_create_table_sql(self):
        engine = VectorSearchEngine()
        ddl = engine.create_table_sql(dim=512)

        assert "CREATE EXTENSION" in ddl
        assert "CREATE TABLE" in ddl
        assert "vector(512)" in ddl
        assert "ivfflat" in ddl

    def test_search_raises_not_implemented(self):
        engine = VectorSearchEngine()
        with pytest.raises(NotImplementedError):
            engine.search(np.zeros(2048))


class TestSearchResult:
    def test_creation(self):
        r = SearchResult(image_id=1, file_path="/tmp/test.jpg", distance=0.1, metadata={})
        assert r.image_id == 1
        assert r.distance == 0.1
