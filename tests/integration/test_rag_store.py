"""FR-K1 / FR-K2 against real Postgres + pgvector (testcontainers).

Run with ``make test-integration`` (needs Docker)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import asyncpg
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from testcontainers.community.postgres import PostgresContainer

from commerce_agent.common.embedding import HashingEncoder
from commerce_agent.rag import store
from commerce_agent.rag.chunking import ItemDoc, Review, chunk_by_kind, chunk_windows
from commerce_agent.rag.index import ChunkFilter, InMemoryVectorIndex, PgVectorIndex

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
ENC = HashingEncoder(dim_=384)
TEXT = "x" * 100

ITEMS = [
    ItemDoc(
        "A1",
        "Turbo Kart racing",
        "Fast kart racing with friends.",
        {"bullets": ["4 player"]},
        ("Video Games", "PC"),
        19.99,
        "Acme",
    ),
    ItemDoc(
        "A2",
        "Puzzle Cube",
        "Rotate blocks to solve puzzles.",
        {"bullets": ["100 levels"]},
        ("Video Games", "Nintendo Switch"),
        39.99,
        "Blocky",
    ),
    ItemDoc(
        "A3",
        "Space Shooter",
        "Shoot asteroids in space.",
        {"bullets": ["arcade"]},
        ("Video Games", "PC"),
        None,
        None,
    ),
]
REVIEWS = {"A1": [Review("A1", "u1", 1, 2.0, 0, "Drifts", TEXT + " the steering drifts a lot")]}


@pytest.fixture(scope="module")
def dsn() -> Iterator[str]:
    with PostgresContainer("pgvector/pgvector:pg16", driver=None) as pg:
        url = pg.get_connection_url()
        cfg = Config(str(REPO / "alembic.ini"))
        cfg.set_main_option(
            "sqlalchemy.url", url.replace("postgresql://", "postgresql+asyncpg://", 1)
        )
        command.upgrade(cfg, "head")
        command.check(cfg)  # models match migration 0002
        asyncio.run(_seed_items(url))
        yield url


async def _seed_items(dsn: str) -> None:
    conn = await asyncpg.connect(dsn, timeout=10, command_timeout=30)
    try:
        for it in ITEMS:
            await conn.execute(
                "INSERT INTO items (item_id, source, title, description, features, category_path,"
                " price, brand) VALUES ($1, 'test', $2, $3, $4::jsonb, $5, $6, $7)",
                it.item_id,
                it.title,
                it.description,
                json.dumps(dict(it.features)),
                list(it.category_path),
                it.price,
                it.brand,
            )
    finally:
        await conn.close()


async def _load(dsn: str) -> dict[str, store.LoadResult]:
    conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
    try:
        docs = await store.fetch_item_docs(conn)
        by_id = {d.item_id: d for d in docs}
        out = {}
        for strategy, fn in (("kind", chunk_by_kind), ("window", chunk_windows)):
            chunks = [c for d in docs for c in fn(d, REVIEWS.get(d.item_id, []))]
            vecs = ENC.encode([c.text for c in chunks])
            out[strategy] = await store.replace_chunks(conn, strategy, chunks, vecs, by_id)  # type: ignore[arg-type]
        return out
    finally:
        await conn.close()


def test_FR_K1_load_is_idempotent_and_counts_match(dsn: str) -> None:
    first = asyncio.run(_load(dsn))
    second = asyncio.run(_load(dsn))
    # kind: 3 titles + 3 features + 3 descriptions + 1 review; window: 1 per (short) item
    assert first["kind"].inserted == 10 and first["window"].inserted == 3
    for r in second.values():
        assert (r.inserted, r.updated, r.deleted) == (0, 0, 0)
    assert second["kind"].total == 10


def test_FR_K1_stale_chunks_are_removed_on_rebuild(dsn: str) -> None:
    async def rebuild_without_review() -> store.LoadResult:
        conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
        try:
            docs = await store.fetch_item_docs(conn)
            chunks = [c for d in docs for c in chunk_by_kind(d, [])]
            vecs = ENC.encode([c.text for c in chunks])
            return await store.replace_chunks(
                conn, "kind", chunks, vecs, {d.item_id: d for d in docs}
            )
        finally:
            await conn.close()

    asyncio.run(_load(dsn))
    result = asyncio.run(rebuild_without_review())
    assert result.deleted == 1 and result.total == 9
    asyncio.run(_load(dsn))  # restore for the other tests


def test_FR_K2_fts_and_filters(dsn: str) -> None:
    async def go() -> tuple[list[str], list[str], list[str]]:
        conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=30)
        try:
            all_hits = await store.fts_search(conn, "kart racing friends", 10, ChunkFilter("kind"))
            pc = await store.fts_search(
                conn, "racing puzzles asteroids", 10, ChunkFilter("kind", category="PC")
            )
            cheap = await store.fts_search(
                conn, "racing puzzles asteroids", 10, ChunkFilter("kind", price_max=20)
            )
            return (
                [h.item_id for h in all_hits],
                [h.item_id for h in pc],
                [h.item_id for h in cheap],
            )
        finally:
            await conn.close()

    asyncio.run(_load(dsn))
    all_ids, pc_ids, cheap_ids = asyncio.run(go())
    assert all_ids[0] == "A1"
    assert set(pc_ids) == {"A1", "A3"}  # A2 is Switch
    assert set(cheap_ids) == {"A1"}  # A3 has no price, A2 costs 39.99


def test_FR_K2_hnsw_matches_exact_search_with_filters(dsn: str) -> None:
    async def go() -> None:
        conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=30)
        try:
            meta, _, vecs = await store.load_all_chunks(conn, "kind")
            exact = InMemoryVectorIndex(meta, vecs)
            ann = PgVectorIndex(conn, ef_search=100)
            q = ENC.encode(["kart racing steering"])[0]
            for flt in (
                ChunkFilter("kind"),
                ChunkFilter("kind", category="PC", kinds=("review", "title")),
            ):
                a = [h.chunk_id for h in await ann.search(q, 5, flt)]
                e = [h.chunk_id for h in await exact.search(q, 5, flt)]
                assert a == e
            plan = "\n".join(
                r[0]
                for r in await conn.fetch(
                    "EXPLAIN SELECT chunk_id FROM item_chunks WHERE strategy = 'kind' "
                    "ORDER BY embedding <=> $1 LIMIT 5",
                    np.asarray(q, dtype=np.float32),
                )
            )
            # The planner may pick a seq scan on a 10-row table; the index must exist though.
            idx = await conn.fetchval(
                "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_item_chunks_hnsw_kind'"
            )
            assert "hnsw" in idx and "strategy = 'kind'" in idx and plan
        finally:
            await conn.close()

    asyncio.run(_load(dsn))
    asyncio.run(go())


def test_FR_K1_bulk_path_rebuilds_identical_hnsw_index(dsn: str) -> None:
    async def bulk_reload() -> store.LoadResult:
        conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
        try:
            await conn.execute("DELETE FROM item_chunks WHERE strategy = 'window'")
            docs = await store.fetch_item_docs(conn)
            chunks = [c for d in docs for c in chunk_windows(d, REVIEWS.get(d.item_id, []))]
            vecs = ENC.encode([c.text for c in chunks])
            by_id = {d.item_id: d for d in docs}
            return await store.replace_chunks(
                conn, "window", chunks, vecs, by_id, bulk_rebuild_min_rows=1
            )
        finally:
            await conn.close()

    asyncio.run(_load(dsn))
    result = asyncio.run(bulk_reload())
    assert result.inserted == 3
    cfg = Config(str(REPO / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", dsn.replace("postgresql://", "postgresql+asyncpg://", 1))
    command.check(cfg)  # the rebuilt index still matches migration 0002


# ----------------------------------------------- BM25 snapshot freshness and FTS fallback


def test_FR_K2_bm25_snapshot_is_tied_to_the_chunk_set_checksum(dsn: str) -> None:
    from commerce_agent.rag.bm25 import BM25Lexical

    async def go() -> None:
        conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
        try:
            lex = BM25Lexical()
            assert await lex.refresh(conn, "kind") is True  # first build
            snap = lex.snapshot("kind")
            assert snap is not None and snap.checksum == await store.chunk_set_checksum(
                conn, "kind"
            )
            assert await lex.refresh(conn, "kind") is False  # fresh: no rebuild
            hits = await lex.search("kart racing", 5, ChunkFilter("kind"))
            assert hits and hits[0].item_id == "A1"

            # Edit one chunk's text: the checksum changes and the snapshot is stale.
            await conn.execute(
                "UPDATE item_chunks SET text = text || ' zebra' "
                "WHERE chunk_id = (SELECT min(chunk_id) FROM item_chunks WHERE item_id = 'A3' "
                "AND strategy = 'kind')"
            )
            assert not await lex.is_fresh(conn, "kind")
            assert await lex.refresh(conn, "kind") is True  # rebuilt
            assert [h.item_id for h in await lex.search("zebra", 5, ChunkFilter("kind"))] == ["A3"]
            # A filter column change (price) is also detected.
            await conn.execute("UPDATE item_chunks SET price = 1 WHERE item_id = 'A2'")
            assert not await lex.is_fresh(conn, "kind")
        finally:
            await conn.close()

    asyncio.run(go())
    asyncio.run(_restore(dsn))


async def _restore(dsn: str) -> None:
    conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
    try:
        await conn.execute("DELETE FROM item_chunks")
    finally:
        await conn.close()
    await _load(dsn)


def test_FR_K2_retriever_falls_back_to_postgres_fts_when_bm25_is_not_ready(dsn: str) -> None:
    from commerce_agent.rag.bm25 import BM25Lexical
    from commerce_agent.rag.retrieval import FTS_FALLBACK, RetrievalConfig, Retriever

    async def go() -> None:
        await _load(dsn)
        conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
        try:
            lex = BM25Lexical()
            retr = Retriever.for_postgres(conn, PgVectorIndex(conn), ENC, bm25=lex)
            cfg = RetrievalConfig(mode="hybrid", depth=5, weights={"lexical": 1, "dense": 0.5})
            flt = ChunkFilter("kind", category="PC")

            cold = await retr.retrieve("kart racing", cfg, flt)  # snapshot not built yet
            assert cold.degraded == [FTS_FALLBACK] and cold.lexical_backend == "fts"
            assert "fts" in cold.timings_ms and cold.chunks[0].item_id == "A1"
            assert {c.item_id for c in cold.chunks} <= {"A1", "A3"}  # SQL filter applied

            await lex.refresh(conn, "kind")
            warm = await retr.retrieve("kart racing", cfg, flt)
            assert warm.degraded == [] and warm.lexical_backend == "bm25"
            assert warm.chunks[0].item_id == "A1"
            assert {c.item_id for c in warm.chunks} <= {"A1", "A3"}  # same filter in process

            lex.invalidate("kind")  # e.g. stale snapshot dropped during a rebuild
            again = await retr.retrieve("kart racing", cfg, flt)
            assert again.degraded == [FTS_FALLBACK]
        finally:
            await conn.close()

    asyncio.run(go())
