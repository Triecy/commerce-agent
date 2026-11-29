"""Postgres access for RAG: item documents, chunk loading, full-text search (FR-K1/K2).

All statements run on connections with enforced connect and statement timeouts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector

from commerce_agent.data.revision import check_revision, current_revision
from commerce_agent.rag.chunking import Chunk, ItemDoc, Strategy
from commerce_agent.rag.index import ChunkFilter, ChunkMeta, FloatMatrix, Hit

RAG_SCHEMA_REVISION = "0002"
# Above this many rows, a load drops the strategy's HNSW index and rebuilds it once after
# the insert: per-row HNSW maintenance for 370k rows exceeded a 10-minute statement timeout.
BULK_REBUILD_MIN_ROWS = 50_000
HNSW_BUILD_MEMORY = "1GB"


def hnsw_index_ddl(strategy: Strategy) -> str:
    """Must stay identical to migration 0002 (an integration test runs `alembic check`)."""
    return (
        f"CREATE INDEX ix_item_chunks_hnsw_{strategy} ON item_chunks USING hnsw "
        "(embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64) "
        f"WHERE strategy = '{strategy}'"
    )


_TOKEN = re.compile(r"[a-z0-9]+")


async def connect(
    dsn: str, *, connect_timeout_s: float, command_timeout_s: float
) -> asyncpg.Connection:
    conn = await asyncpg.connect(dsn, timeout=connect_timeout_s, command_timeout=command_timeout_s)
    try:
        check_revision(await current_revision(conn), RAG_SCHEMA_REVISION)
        await register_vector(conn)
    except BaseException:
        await conn.close()
        raise
    return conn


async def fetch_item_docs(conn: asyncpg.Connection) -> list[ItemDoc]:
    rows = await conn.fetch(
        "SELECT item_id, title, description, features::text AS features, category_path, "
        "price, brand FROM items ORDER BY item_id"
    )
    return [
        ItemDoc(
            item_id=r["item_id"],
            title=r["title"],
            description=r["description"],
            features=json.loads(r["features"]),
            category_path=tuple(r["category_path"] or ()),
            price=float(r["price"]) if r["price"] is not None else None,
            brand=r["brand"],
        )
        for r in rows
    ]


@dataclass(frozen=True, slots=True)
class LoadResult:
    strategy: str
    inserted: int
    updated: int
    deleted: int
    total: int


_STAGE_COLUMNS = (
    "chunk_id",
    "item_id",
    "strategy",
    "kind",
    "ord",
    "text",
    "embedding",
    "category_path",
    "price",
    "meta",
)


async def replace_chunks(
    conn: asyncpg.Connection,
    strategy: Strategy,
    chunks: Sequence[Chunk],
    vectors: FloatMatrix,
    items: dict[str, ItemDoc],
    *,
    bulk_rebuild_min_rows: int = BULK_REBUILD_MIN_ROWS,
) -> LoadResult:
    """Make ``item_chunks`` for ``strategy`` equal to ``chunks``, in one transaction.

    Idempotent: unchanged rows are not touched, so a second run reports 0/0/0. A large
    first load (no rows of this strategy yet, or many changes) drops and rebuilds the
    strategy's HNSW index inside the same transaction, so readers never see it missing.
    """
    if len(chunks) != len(vectors):
        raise ValueError("one vector per chunk")
    if any(c.strategy != strategy for c in chunks):
        raise ValueError("all chunks must use the given strategy")
    records = []
    for c, v in zip(chunks, vectors, strict=True):
        item = items[c.item_id]
        price = Decimal(f"{item.price:.2f}") if item.price is not None else None
        records.append(
            (
                c.chunk_id,
                c.item_id,
                c.strategy,
                c.kind,
                c.ord,
                c.text,
                np.asarray(v, dtype=np.float32),
                list(item.category_path),
                price,
                json.dumps(dict(c.meta), sort_keys=True),
            )
        )
    async with conn.transaction():
        await conn.execute(
            "CREATE TEMP TABLE stage_chunks (chunk_id text PRIMARY KEY, item_id text, "
            "strategy text, kind text, ord int, text text, embedding vector(384), "
            "category_path text[], price numeric(12,2), meta text) ON COMMIT DROP"
        )
        await conn.copy_records_to_table("stage_chunks", records=records, columns=_STAGE_COLUMNS)
        deleted = await conn.fetchval(
            "WITH d AS (DELETE FROM item_chunks c WHERE c.strategy = $1 AND NOT EXISTS "
            "(SELECT 1 FROM stage_chunks s WHERE s.chunk_id = c.chunk_id) RETURNING 1) "
            "SELECT count(*) FROM d",
            strategy,
        )
        existing = int(
            await conn.fetchval("SELECT count(*) FROM item_chunks WHERE strategy = $1", strategy)
        )
        pending = await conn.fetchval(
            "SELECT count(*) FROM stage_chunks s LEFT JOIN item_chunks c USING (chunk_id) "
            "WHERE c.chunk_id IS NULL "
            "OR (c.text, c.embedding) IS DISTINCT FROM (s.text, s.embedding)"
        )
        rebuild = int(pending) >= bulk_rebuild_min_rows or (
            existing == 0 and len(chunks) >= bulk_rebuild_min_rows
        )
        if rebuild:
            await conn.execute(f"DROP INDEX IF EXISTS ix_item_chunks_hnsw_{strategy}")
        changed = await conn.fetch(
            "INSERT INTO item_chunks AS c (chunk_id, item_id, strategy, kind, ord, text, "
            "embedding, category_path, price, meta) "
            "SELECT chunk_id, item_id, strategy, kind, ord, text, embedding, category_path, "
            "price, meta::jsonb FROM stage_chunks ORDER BY chunk_id "
            "ON CONFLICT (chunk_id) DO UPDATE SET item_id = EXCLUDED.item_id, "
            "kind = EXCLUDED.kind, ord = EXCLUDED.ord, text = EXCLUDED.text, "
            "embedding = EXCLUDED.embedding, category_path = EXCLUDED.category_path, "
            "price = EXCLUDED.price, meta = EXCLUDED.meta "
            "WHERE (c.text, c.embedding, c.category_path, c.price, c.meta) IS DISTINCT FROM "
            "(EXCLUDED.text, EXCLUDED.embedding, EXCLUDED.category_path, EXCLUDED.price, "
            "EXCLUDED.meta) "
            "RETURNING (xmax = 0) AS inserted"
        )
        if rebuild:
            await conn.execute(f"SET LOCAL maintenance_work_mem = '{HNSW_BUILD_MEMORY}'")
            # Serial build: a parallel build puts its memory in /dev/shm, which Docker caps
            # at 64 MB by default ("could not resize shared memory segment").
            await conn.execute("SET LOCAL max_parallel_maintenance_workers = 0")
            await conn.execute(hnsw_index_ddl(strategy))
        total = await conn.fetchval(
            "SELECT count(*) FROM item_chunks WHERE strategy = $1", strategy
        )
    inserted = sum(1 for r in changed if r["inserted"])
    return LoadResult(strategy, inserted, len(changed) - inserted, int(deleted), int(total))


# --------------------------------------------------------------------------- full-text


def or_tsquery(query: str) -> str:
    """Lower-cased alphanumeric tokens joined with ``|`` for ``to_tsquery``.

    ``websearch_to_tsquery`` ANDs every term, which returns nothing for most natural-
    language questions; OR-ing them and ranking is the BM25-like behavior we want.
    Tokens are restricted to ``[a-z0-9]+``, so no tsquery syntax can be injected.
    """
    return " | ".join(dict.fromkeys(_TOKEN.findall(query.lower())))


async def fts_search(conn: asyncpg.Connection, query: str, k: int, flt: ChunkFilter) -> list[Hit]:
    """Postgres full-text search ranked by ``ts_rank`` (length-normalized, no IDF)."""
    tsq = or_tsquery(query)
    if not tsq:
        return []
    where, params = flt.sql(first_param=3)
    # Only validated literals and $n placeholders are interpolated (ChunkFilter.sql).
    sql = (
        "SELECT chunk_id, item_id, ts_rank(tsv, q, 1) AS score "
        "FROM item_chunks, to_tsquery('english', $1) AS q "
        f"WHERE {where} AND tsv @@ q ORDER BY score DESC, chunk_id LIMIT $2"
    )
    rows = await conn.fetch(sql, tsq, k, *params)
    return [Hit(r["chunk_id"], r["item_id"], float(r["score"])) for r in rows]


async def fetch_chunks(
    conn: asyncpg.Connection, chunk_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    rows = await conn.fetch(
        "SELECT chunk_id, item_id, kind, text, meta::text AS meta FROM item_chunks "
        "WHERE chunk_id = ANY($1::text[])",
        list(chunk_ids),
    )
    return {
        r["chunk_id"]: {
            "item_id": r["item_id"],
            "kind": r["kind"],
            "text": r["text"],
            "meta": json.loads(r["meta"]),
        }
        for r in rows
    }


async def load_all_chunks(
    conn: asyncpg.Connection, strategy: Strategy
) -> tuple[list[ChunkMeta], list[str], FloatMatrix]:
    """Every chunk of a strategy with its vector (for exact search and BM25 in E3)."""
    rows = await conn.fetch(
        "SELECT chunk_id, item_id, strategy, kind, category_path, price, text, embedding "
        "FROM item_chunks WHERE strategy = $1 ORDER BY chunk_id",
        strategy,
    )
    meta = [
        ChunkMeta(
            r["chunk_id"],
            r["item_id"],
            r["strategy"],
            r["kind"],
            tuple(r["category_path"] or ()),
            float(r["price"]) if r["price"] is not None else None,
        )
        for r in rows
    ]
    texts = [r["text"] for r in rows]
    if not rows:
        return meta, texts, np.zeros((0, 384), dtype=np.float32)
    vectors = np.stack([_as_array(r["embedding"]) for r in rows])
    return meta, texts, vectors


# Every column the BM25 snapshot depends on (text and the filter columns), per chunk.
_CHECKSUM_SQL = (
    "SELECT count(*) AS n, coalesce(md5(string_agg(md5(concat_ws('|', chunk_id, item_id, kind, "
    "coalesce(price::text, ''), coalesce(array_to_string(category_path, '>'), ''), text)), '' "
    "ORDER BY chunk_id)), '') AS h FROM item_chunks WHERE strategy = $1"
)


async def chunk_set_checksum(conn: asyncpg.Connection, strategy: Strategy) -> str:
    """Checksum of one strategy's chunk set: changes whenever a chunk is added, removed or
    edited (text, item, kind, price, category). Used to detect a stale BM25 snapshot."""
    row = await conn.fetchrow(_CHECKSUM_SQL, strategy)
    if row is None:  # an aggregate always returns one row
        raise RuntimeError("checksum query returned no row")
    return f"{row['n']}:{row['h']}"


async def load_chunk_texts(
    conn: asyncpg.Connection, strategy: Strategy
) -> tuple[str, list[ChunkMeta], list[str]]:
    """Checksum, metadata and texts read from one consistent snapshot (no embeddings)."""
    async with conn.transaction(isolation="repeatable_read", readonly=True):
        checksum = await chunk_set_checksum(conn, strategy)
        rows = await conn.fetch(
            "SELECT chunk_id, item_id, strategy, kind, category_path, price, text "
            "FROM item_chunks WHERE strategy = $1 ORDER BY chunk_id",
            strategy,
        )
    meta = [
        ChunkMeta(
            r["chunk_id"],
            r["item_id"],
            r["strategy"],
            r["kind"],
            tuple(r["category_path"] or ()),
            float(r["price"]) if r["price"] is not None else None,
        )
        for r in rows
    ]
    return checksum, meta, [r["text"] for r in rows]


def _as_array(value: Any) -> FloatMatrix:
    """pgvector >= 0.5 decodes to ``Vector``; older codecs return numpy arrays."""
    raw = value.to_numpy() if hasattr(value, "to_numpy") else value
    return np.asarray(raw, dtype=np.float32)
