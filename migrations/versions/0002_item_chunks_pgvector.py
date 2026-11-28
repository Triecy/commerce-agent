"""RAG chunks with pgvector embeddings and full-text search (FR-K1, FR-K2, ADR-0003).

* ``embedding vector(384)``: BAAI/bge-small-en-v1.5 (pinned, ADR-0012), cosine distance.
* One partial HNSW index per chunking strategy, so a strategy-filtered ANN query uses an
  index that holds only that strategy's vectors (no post-filtering loss).
* ``tsv`` is a stored generated column (``english`` configuration) with a GIN index.
* ``category_path`` and ``price`` are copied from ``items`` so SQL filters apply in the
  same scan as the vector / text match (FR-K2).
* Review chunks contain review text: the table lives only in the local database
  (SPEC §5.4); ``meta.ref`` is a hash, not a user ID.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_DIM = 384


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "item_chunks",
        sa.Column("chunk_id", sa.Text(), primary_key=True),
        sa.Column("item_id", sa.Text(), sa.ForeignKey("items.item_id"), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("ord", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english'::regconfig, text)", persisted=True),
            nullable=False,
        ),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column(
            "category_path",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
        sa.Column("price", sa.Numeric(12, 2), nullable=True),
        sa.Column(
            "meta",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint("strategy IN ('kind', 'window')", name="ck_item_chunks_strategy"),
        sa.CheckConstraint(
            "kind IN ('title', 'features', 'description', 'review', 'window')",
            name="ck_item_chunks_kind",
        ),
        comment="RAG chunks (FR-K1); review chunks hold review text: local database only",
    )
    op.create_index("ix_item_chunks_item_id", "item_chunks", ["item_id"])
    op.create_index("ix_item_chunks_strategy_kind", "item_chunks", ["strategy", "kind"])
    op.create_index("ix_item_chunks_price", "item_chunks", ["price"])
    op.create_index(
        "ix_item_chunks_category_path",
        "item_chunks",
        ["category_path"],
        postgresql_using="gin",
    )
    op.create_index("ix_item_chunks_tsv", "item_chunks", ["tsv"], postgresql_using="gin")
    for strategy in ("kind", "window"):
        op.create_index(
            f"ix_item_chunks_hnsw_{strategy}",
            "item_chunks",
            ["embedding"],
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=sa.text(f"strategy = '{strategy}'"),
        )


def downgrade() -> None:
    op.drop_table("item_chunks")  # drops its indexes; the extension stays (cheap, shared)
