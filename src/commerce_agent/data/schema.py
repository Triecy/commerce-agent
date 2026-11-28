"""Canonical Schema, P1 subset (SPEC §5.2): items, users, interactions, inventory.

The Alembic migrations in ``migrations/`` are the source of truth for the database;
these models mirror them, and an integration test (``alembic check``) fails if the two
drift apart. Tables owned by later phases are added by their own migrations:
``item_chunks`` (P3, FR-K1; migration 0002), ``reservations`` (P4, FR-I1), experiment
tables (P4, FR-X3) and ``outbox`` (P5, FR-E2).
"""

from __future__ import annotations

import enum
from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    REAL,
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Text,
    func,
    text,
)
from sqlalchemy import text as sql_text  # `text` is also a column name below
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class InteractionType(enum.StrEnum):
    VIEW = "view"
    CART = "cart"
    PURCHASE = "purchase"
    REVIEW = "review"


class Item(Base):
    __tablename__ = "items"
    __table_args__ = (CheckConstraint("price IS NULL OR price >= 0", name="ck_items_price"),)

    item_id: Mapped[str] = mapped_column(Text, primary_key=True)
    source: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text, server_default="")
    features: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    category_path: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default=text("'{}'::text[]")
    )
    price: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    brand: Mapped[str | None] = mapped_column(Text)
    image_url: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    source: Mapped[str] = mapped_column(Text)


class Interaction(Base):
    __tablename__ = "interactions"
    __table_args__ = (
        Index("ix_interactions_item_id", "item_id"),
        Index("ix_interactions_ts", "ts"),
    )

    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), primary_key=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("items.item_id"), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    type: Mapped[InteractionType] = mapped_column(
        Enum(
            InteractionType,
            name="interaction_type",
            values_callable=lambda e: [m.value for m in e],
        ),
        primary_key=True,
    )
    value: Mapped[float | None] = mapped_column(REAL)


class Inventory(Base):
    """SIMULATED stock (FR-D3). Mutated only through the inventory module from P4 on."""

    __tablename__ = "inventory"
    __table_args__ = (
        CheckConstraint("available >= 0", name="ck_inventory_available_nonneg"),
        CheckConstraint("reserved >= 0", name="ck_inventory_reserved_nonneg"),
        {"comment": "SIMULATED inventory (FR-D3); not real stock data"},
    )

    item_id: Mapped[str] = mapped_column(ForeignKey("items.item_id"), primary_key=True)
    available: Mapped[int] = mapped_column(Integer)
    reserved: Mapped[int] = mapped_column(Integer, server_default="0")
    version: Mapped[int] = mapped_column(BigInteger, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


EMBEDDING_DIM = 384  # BAAI/bge-small-en-v1.5 (ADR-0012)


class ItemChunk(Base):
    """RAG chunk (FR-K1). Review chunks hold review text: local database only (SPEC §5.4)."""

    __tablename__ = "item_chunks"
    __table_args__ = (
        CheckConstraint("strategy IN ('kind', 'window')", name="ck_item_chunks_strategy"),
        CheckConstraint(
            "kind IN ('title', 'features', 'description', 'review', 'window')",
            name="ck_item_chunks_kind",
        ),
        Index("ix_item_chunks_item_id", "item_id"),
        Index("ix_item_chunks_strategy_kind", "strategy", "kind"),
        Index("ix_item_chunks_price", "price"),
        Index("ix_item_chunks_category_path", "category_path", postgresql_using="gin"),
        Index("ix_item_chunks_tsv", "tsv", postgresql_using="gin"),
        *(
            Index(
                f"ix_item_chunks_hnsw_{strategy}",
                "embedding",
                postgresql_using="hnsw",
                postgresql_with={"m": 16, "ef_construction": 64},
                postgresql_ops={"embedding": "vector_cosine_ops"},
                postgresql_where=sql_text(f"strategy = '{strategy}'"),
            )
            for strategy in ("kind", "window")
        ),
        {"comment": "RAG chunks (FR-K1); review chunks hold review text: local database only"},
    )

    chunk_id: Mapped[str] = mapped_column(Text, primary_key=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("items.item_id"))
    strategy: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    ord: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english'::regconfig, text)", persisted=True)
    )
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM))
    category_path: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default=sql_text("'{}'::text[]")
    )
    price: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    meta: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=sql_text("'{}'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
