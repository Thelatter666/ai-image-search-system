"""initial

Revision ID: 616e10aebc0d
Revises:
Create Date: 2026-07-09 23:21:53.518704

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from config.settings import settings


# revision identifiers, used by Alembic.
revision: str = '616e10aebc0d'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create images table with pgvector columns and HNSW indexes."""
    # Enable pgvector extension
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # Create images table
    op.create_table(
        "images",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("detected_objects", postgresql.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("color_hog_vector", Vector(settings.ML_VECTOR_DIM), nullable=True),
        sa.Column("deep_vector", Vector(settings.DEEP_VECTOR_DIM), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_images_filename"), "images", ["filename"], unique=False)

    # HNSW vector indexes for fast approximate nearest-neighbour search
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_images_color_hog_vector "
        "ON images USING hnsw (color_hog_vector vector_cosine_ops)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_images_deep_vector "
        "ON images USING hnsw (deep_vector vector_cosine_ops)"
    )


def downgrade() -> None:
    """Drop images table and indexes."""
    op.drop_index("idx_images_deep_vector", table_name="images", if_exists=True)
    op.drop_index("idx_images_color_hog_vector", table_name="images", if_exists=True)
    op.drop_index(op.f("ix_images_filename"), table_name="images", if_exists=True)
    op.drop_table("images")
