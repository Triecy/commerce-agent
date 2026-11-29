"""E3 end to end on a tiny catalog in a real pgvector container, with offline stand-ins
for the encoder and the reranker. Checks the pipeline runs and that the committed
per-query records hold IDs and numbers only (SPEC §5.4)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import asyncpg
import pytest
from alembic import command
from alembic.config import Config
from testcontainers.community.postgres import PostgresContainer

from commerce_agent.common.embedding import HashingEncoder
from commerce_agent.rag import store
from commerce_agent.rag.chunking import Review, chunk_by_kind, chunk_windows
from commerce_agent.rag.eval.e3 import E3Params, render_report, run_e3
from commerce_agent.rag.rerank import OverlapReranker

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
ENC = HashingEncoder(dim_=384)
TOPICS = [
    "kart racing",
    "block puzzle",
    "space shooter",
    "farm life",
    "golf swing",
    "zombie horror",
]


def _desc(i: int) -> str:
    t = TOPICS[i % len(TOPICS)]
    return (
        f"Item number {i} is a {t} title for every player. "
        f"Players enjoy unique {t} challenge number {i} with friends across many levels tonight."
    )


@pytest.fixture(scope="module")
def dsn() -> Iterator[str]:
    with PostgresContainer("pgvector/pgvector:pg16", driver=None) as pg:
        url = pg.get_connection_url()
        cfg = Config(str(REPO / "alembic.ini"))
        cfg.set_main_option(
            "sqlalchemy.url", url.replace("postgresql://", "postgresql+asyncpg://", 1)
        )
        command.upgrade(cfg, "head")
        asyncio.run(_seed(url))
        yield url


async def _seed(dsn: str) -> None:
    conn = await asyncpg.connect(dsn, timeout=10, command_timeout=60)
    try:
        for i in range(24):
            await conn.execute(
                "INSERT INTO items (item_id, source, title, description, features, category_path,"
                " price) VALUES ($1, 'test', $2, $3, $4::jsonb, $5, $6)",
                f"I{i:02d}",
                f"Title {i}",
                _desc(i),
                json.dumps({"bullets": ["fun"]}),
                ["Video Games", "PC" if i % 2 else "Switch"],
                10.0 + i,
            )
    finally:
        await conn.close()
    conn = await store.connect(dsn, connect_timeout_s=10, command_timeout_s=60)
    try:
        docs = await store.fetch_item_docs(conn)
        by_id = {d.item_id: d for d in docs}
        review = {
            d.item_id: [Review(d.item_id, "u", 1, 2.0, 0, "", "x" * 100 + " it broke")]
            for d in docs
        }
        for strategy, fn in (("kind", chunk_by_kind), ("window", chunk_windows)):
            chunks = [c for d in docs for c in fn(d, review[d.item_id])]
            await store.replace_chunks(
                conn, strategy, chunks, ENC.encode([c.text for c in chunks]), by_id
            )  # type: ignore[arg-type]
    finally:
        await conn.close()


def test_FR_K5_e3_runs_end_to_end_and_records_hold_no_text(dsn: str, tmp_path: Path) -> None:
    result = asyncio.run(
        run_e3(
            E3Params(n_items=24, n_boot=50, latency_queries=5),
            dsn=dsn,
            timeouts=(10, 60),
            encoder=ENC,
            reranker=OverlapReranker(),
            private_dir=tmp_path,
        )
    )
    assert (tmp_path / "queries.jsonl.gz").exists()
    assert result["labels"]["queries"] >= 24
    by_set = result["results"]["by_set"]
    assert by_set["metadata"]["arms"]["hybrid"]["recall@10"]["mean"] > 0
    assert "hybrid+ce@50" in by_set["heldout"]["arms"]
    assert set(result["latency"]["hybrid+ce@50"]) >= {"embed", "fts", "ann", "fuse", "rerank"}
    meta_arms = by_set["metadata"]["arms"]
    for arm in (
        "hybrid+ce@20:window",
        "fts+ce@20:window",
        "bm25+ce@50:window",
        "dense:prefix:window",
        "hybrid+ce@20:prefix:window",
    ):
        assert arm in meta_arms
    assert "fts+ce@20:window" in by_set["metadata"]["vs_default"]
    assert "bm25+ce@20:window" not in by_set["metadata"]["vs_default"]  # the default
    ann = result["ann_recall@10_vs_exact"]
    assert set(ann) == {"ef40", "ef100", "ef200", "ef400", "serving"}
    assert set(result["latency"]) >= {
        "fts+ce@20:window",
        "bm25+ce@20:window",
        "bm25+dense+ce@20:window",
    }
    for name, stages in result["latency"].items():
        assert ("bm25" in stages) == name.startswith("bm25"), name
    assert result["bm25_index"]["fresh_after_build"] is True
    assert "bm25+dense+ce@20:window" in by_set["metadata"]["vs_default"]
    allowed = {
        "qid",
        "set",
        "split",
        "target",
        "source_field",
        "excluded_chunks",
        "group_size",
        "ranks",
        "metrics",
    }
    for rec in result["records"]:
        assert set(rec) == allowed
        assert not any(isinstance(v, str) and " " in v for v in rec.values())
    meta = {
        "git_commit": "test",
        "git_dirty": False,
        "generated_at": "now",
        "machine": {"summary": "test machine"},
        "did_not_work": ["- none"],
    }
    report = render_report(result, meta, ["- smoke"])
    assert "## Limitations" in report and "## What was tried and did not work" in report
