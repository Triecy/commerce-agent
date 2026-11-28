"""``make chunks``: select reviews, chunk, embed and load ``item_chunks`` (FR-K1).

Steps (idempotent; a second run changes nothing):

1. Read the catalog from ``items`` (needs ``make data`` and migration 0002).
2. Stream the pinned raw review file (checksum verified) and select at most
   ``REVIEW_CAP`` reviews per item with the ADR-0013 rule.
3. Write the selection to ``data/private/rag/review_selection.jsonl.gz`` (contains
   review text: git-ignored, SPEC §5.4) with stable bytes, and record its SHA-256.
4. Build ``kind`` and ``window`` chunks, embed them with the pinned bge-small model
   (sharded on-disk cache, so an interrupted run resumes), and replace each strategy's
   rows in one transaction.
5. Write counts and selection statistics (no text) to ``docs/results/p3-chunk-stats.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import io
import json
import logging
import statistics
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from commerce_agent.common.config import get_settings
from commerce_agent.common.embedding import (
    SentenceTransformerEncoder,
    TextEncoder,
    cached_encode,
)
from commerce_agent.common.logging import configure_logging
from commerce_agent.data.download import fetch, sha256_of
from commerce_agent.data.sources import VIDEO_GAMES
from commerce_agent.rag import store
from commerce_agent.rag.chunking import (
    LOW_RATING,
    MIN_REVIEW_CHARS,
    REVIEW_CAP,
    WINDOW_STRIDE,
    WINDOW_WORDS,
    Chunk,
    ItemDoc,
    Review,
    ReviewSelector,
    Strategy,
    chunk_by_kind,
    chunk_windows,
)
from commerce_agent.rag.index import FloatMatrix

logger = logging.getLogger(__name__)

SHARD = 8192
SELECTION_PATH = Path("data/private/rag/review_selection.jsonl.gz")
STATS_PATH = Path("docs/results/p3-chunk-stats.json")


def iter_reviews(path: Path, item_ids: set[str]) -> Iterator[tuple[Review, bool]]:
    """Yield ``(review, eligible)`` for catalog items from the raw review file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            item = r.get("parent_asin")
            if item not in item_ids:
                continue
            review = Review(
                item_id=item,
                user_id=str(r.get("user_id") or ""),
                ts_ms=int(r.get("timestamp") or 0),
                rating=float(r.get("rating") or 0.0),
                helpful=int(r.get("helpful_vote") or 0),
                title=str(r.get("title") or ""),
                text=str(r.get("text") or ""),
            )
            yield review, review.eligible()


def select_all(path: Path, item_ids: set[str]) -> tuple[dict[str, list[Review]], dict[str, Any]]:
    selector = ReviewSelector(REVIEW_CAP)
    eligible: Counter[str] = Counter()
    eligible_low: Counter[str] = Counter()
    ratings: list[float] = []
    years: list[float] = []
    total = 0
    for review, ok in iter_reviews(path, item_ids):
        total += 1
        if not ok:
            continue
        eligible[review.item_id] += 1
        eligible_low[review.item_id] += review.rating <= LOW_RATING
        ratings.append(review.rating)
        years.append(_year(review.ts_ms))
        selector.add(review)
    selected = selector.result()
    picked = [r for rs in selected.values() for r in rs]
    stats = {
        "reviews_for_catalog_items": total,
        "eligible_reviews": int(sum(eligible.values())),
        "selected_reviews": len(picked),
        "items_with_selected_reviews": sum(1 for rs in selected.values() if rs),
        "items_with_fewer_than_cap": sum(
            1 for i in item_ids if len(selected.get(i, [])) < REVIEW_CAP
        ),
        "items_with_eligible_low_rated": sum(1 for i in item_ids if eligible_low[i] > 0),
        "items_with_selected_low_rated": sum(
            1 for rs in selected.values() if any(r.rating <= LOW_RATING for r in rs)
        ),
        "mean_rating": {"eligible": _mean(ratings), "selected": _mean([r.rating for r in picked])},
        "share_rating_le_2": {
            "eligible": _share(ratings, LOW_RATING),
            "selected": _share([r.rating for r in picked], LOW_RATING),
        },
        "median_year": {
            "eligible": round(statistics.median(years), 2) if years else None,
            "selected": round(statistics.median(_year(r.ts_ms) for r in picked), 2)
            if picked
            else None,
        },
        "selected_with_zero_helpful_votes": sum(1 for r in picked if r.helpful == 0),
    }
    return selected, stats


def _year(ts_ms: int) -> float:
    return 1970 + ts_ms / 1000 / 31_556_952


def _mean(xs: Sequence[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _share(xs: Sequence[float], low: float) -> float | None:
    return round(sum(1 for x in xs if x <= low) / len(xs), 4) if xs else None


def write_selection(selected: dict[str, list[Review]], path: Path) -> str:
    """Stable-bytes gzip JSONL (contains review text: data/private only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    for item_id in sorted(selected):
        for rank, r in enumerate(selected[item_id]):
            record = {
                "item_id": r.item_id,
                "rank": rank,
                "user_id": r.user_id,
                "ts_ms": r.ts_ms,
                "rating": r.rating,
                "helpful": r.helpful,
                "title": r.title,
                "text": r.text,
            }
            buffer.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(buffer.getvalue().encode("utf-8"))
    return sha256_of(path)


def build_chunks(
    items: Sequence[ItemDoc], selected: dict[str, list[Review]]
) -> dict[Strategy, list[Chunk]]:
    out: dict[Strategy, list[Chunk]] = {"kind": [], "window": []}
    for item in items:
        reviews = selected.get(item.item_id, [])
        out["kind"].extend(chunk_by_kind(item, reviews))
        out["window"].extend(chunk_windows(item, reviews))
    return out


def encode_sharded(encoder: TextEncoder, texts: Sequence[str], cache_dir: Path) -> FloatMatrix:
    parts = []
    for start in range(0, len(texts), SHARD):
        parts.append(cached_encode(encoder, texts[start : start + SHARD], cache_dir))
        logger.info("encoded", extra={"done": min(start + SHARD, len(texts)), "of": len(texts)})
    return np.concatenate(parts) if parts else np.zeros((0, encoder.dim), dtype=np.float32)


def chunk_stats(chunks: dict[Strategy, list[Chunk]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for strategy, cs in chunks.items():
        kinds = Counter(c.kind for c in cs)
        chars = sorted(len(c.text) for c in cs)
        out[strategy] = {
            "chunks": len(cs),
            "items": len({c.item_id for c in cs}),
            "by_kind": dict(sorted(kinds.items())),
            "chars": {
                "median": chars[len(chars) // 2] if chars else 0,
                "p90": chars[int(0.9 * len(chars))] if chars else 0,
                "max": chars[-1] if chars else 0,
            },
        }
    return out


async def run(
    dsn: str,
    *,
    raw_dir: Path,
    cache_dir: Path,
    encoder: TextEncoder,
    strategies: Sequence[Strategy],
    timeouts: tuple[float, float],
) -> dict[str, Any]:
    started = time.perf_counter()
    conn = await store.connect(dsn, connect_timeout_s=timeouts[0], command_timeout_s=timeouts[1])
    try:
        items = await store.fetch_item_docs(conn)
        if not items:
            raise RuntimeError("items table is empty; run `make data` first")
        by_id = {i.item_id: i for i in items}
        reviews_path = fetch(VIDEO_GAMES.reviews, raw_dir, timeout_s=120.0)
        selected, selection_stats = select_all(reviews_path, set(by_id))
        selection_sha = write_selection(selected, SELECTION_PATH)
        chunks = build_chunks(items, selected)
        loads = {}
        for strategy in strategies:
            texts = [c.text for c in chunks[strategy]]
            vectors = encode_sharded(encoder, texts, cache_dir)
            result = await store.replace_chunks(conn, strategy, chunks[strategy], vectors, by_id)
            loads[strategy] = asdict(result)
            logger.info("loaded chunks", extra=asdict(result))
    finally:
        await conn.close()
    return {
        "dataset": VIDEO_GAMES.source,
        "items": len(items),
        "encoder": encoder.identity,
        "rule": {
            "review_cap": REVIEW_CAP,
            "min_review_chars": MIN_REVIEW_CHARS,
            "low_rating": LOW_RATING,
            "order": "helpful_vote desc, timestamp desc, user_id",
            "low_rated_guarantee": True,
            "window_words": WINDOW_WORDS,
            "window_stride": WINDOW_STRIDE,
        },
        "review_selection": selection_stats,
        "review_selection_sha256": selection_sha,
        "chunks": chunk_stats(chunks),
        "load": loads,
        "seconds": round(time.perf_counter() - started, 1),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/embeddings"))
    parser.add_argument("--strategies", default="kind,window")
    parser.add_argument("--stats-out", type=Path, default=STATS_PATH)
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, "console")
    strategies: list[Strategy] = []
    for s in args.strategies.split(","):
        if s not in ("kind", "window"):
            parser.error(f"unknown strategy {s!r}")
        strategies.append(s)
    stats = asyncio.run(
        run(
            settings.postgres_dsn_asyncpg,
            raw_dir=args.raw_dir,
            cache_dir=args.cache_dir,
            encoder=SentenceTransformerEncoder(),
            strategies=strategies,
            timeouts=(settings.db_connect_timeout_s, settings.db_bulk_timeout_s),
        )
    )
    stats_for_file = {k: v for k, v in stats.items() if k not in ("load", "seconds")}
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats_for_file, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"load": stats["load"], "seconds": stats["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
