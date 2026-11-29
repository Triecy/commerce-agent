"""Hybrid retrieval: lexical + vector, RRF fusion, filters, optional rerank (FR-K2/K3).

Lexical route (ADR-0014): in-process BM25 (:mod:`commerce_agent.rag.bm25`) is the primary
backend; Postgres full-text search is the fallback. When BM25 is not ready, stale or
fails, the retriever uses FTS and reports ``lexical_fts_fallback`` in ``degraded``
(SPEC §7.2, Flow Q ladder). Both backends apply the same :class:`ChunkFilter`.

Stages and what each one is timed as (E3 reports p50/p95 per stage):

``bm25``    in-process BM25, top ``depth``                 -- lexical and hybrid
``fts``     Postgres full-text search, top ``depth``       -- when FTS serves the route
``embed``   encode the query (bge-small, CPU)              -- dense and hybrid
``ann``     pgvector HNSW search, top ``depth``            -- dense and hybrid
``fuse``    weighted Reciprocal Rank Fusion                -- hybrid only
``rerank``  fetch texts + cross-encoder on the top ``rerank_candidates``; the rest
            stay below them in fused order                 -- when enabled

``score(c) = sum_r w_r / (k + rank_r(c))`` over the routes (``lexical``, ``dense``) that
returned chunk ``c``; ties are broken by ``chunk_id`` so the output is deterministic.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import asyncpg

from commerce_agent.common.embedding import TextEncoder
from commerce_agent.rag import store
from commerce_agent.rag.bm25 import BM25Lexical
from commerce_agent.rag.index import ChunkFilter, Hit, VectorIndex
from commerce_agent.rag.rerank import Reranker

logger = logging.getLogger(__name__)

Mode = Literal["lexical", "dense", "hybrid"]
LexicalBackend = Literal["bm25", "fts"]
LexicalSearch = Callable[[str, int, ChunkFilter], Awaitable[list[Hit]]]
TextLookup = Callable[[Sequence[str]], Awaitable[dict[str, str]]]
FTS_FALLBACK = "lexical_fts_fallback"


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    mode: Mode = "hybrid"
    lexical: LexicalBackend = "bm25"
    depth: int = 50
    rrf_k: float = 60.0
    weights: Mapping[str, float] = field(default_factory=lambda: {"lexical": 1.0, "dense": 1.0})
    rerank: bool = False
    rerank_candidates: int = 50
    top_k: int = 20
    query_prefix: str = ""  # prepended to the query before encoding (dense route only)

    def __post_init__(self) -> None:
        if self.depth < 1 or self.top_k < 1 or self.rerank_candidates < 1:
            raise ValueError("depth, top_k and rerank_candidates must be >= 1")


@dataclass(frozen=True, slots=True)
class Retrieved:
    chunk_id: str
    item_id: str
    score: float
    ranks: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[Retrieved]
    timings_ms: dict[str, float]
    degraded: list[str] = field(default_factory=list)
    lexical_backend: str | None = None  # the backend that actually served the lexical route


def rrf(
    routes: Mapping[str, Sequence[Hit]], weights: Mapping[str, float], k: float
) -> list[Retrieved]:
    scores: dict[str, float] = {}
    items: dict[str, str] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, hits in routes.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + w / (k + rank)
            items[h.chunk_id] = h.item_id
            ranks.setdefault(h.chunk_id, {})[name] = rank
    order = sorted(scores, key=lambda c: (-scores[c], c))
    return [Retrieved(c, items[c], scores[c], ranks[c]) for c in order]


def _single(name: str, hits: Sequence[Hit]) -> list[Retrieved]:
    return [Retrieved(h.chunk_id, h.item_id, h.score, {name: i}) for i, h in enumerate(hits, 1)]


class Retriever:
    def __init__(
        self,
        *,
        lexical: Mapping[str, LexicalSearch],
        vectors: VectorIndex,
        encoder: TextEncoder,
        texts: TextLookup,
        reranker: Reranker | None = None,
    ) -> None:
        """``lexical`` maps backend names (``bm25``, ``fts``) to search functions; ``fts``
        is the fallback when the configured backend is unavailable."""
        self.lexical = dict(lexical)
        self.vectors = vectors
        self.encoder = encoder
        self.texts = texts
        self.reranker = reranker

    @classmethod
    def for_postgres(
        cls,
        conn: asyncpg.Connection,
        vectors: VectorIndex,
        encoder: TextEncoder,
        reranker: Reranker | None = None,
        bm25: BM25Lexical | None = None,
    ) -> Retriever:
        async def fts(query: str, k: int, flt: ChunkFilter) -> list[Hit]:
            return await store.fts_search(conn, query, k, flt)

        async def texts(ids: Sequence[str]) -> dict[str, str]:
            rows = await store.fetch_chunks(conn, ids)
            return {cid: str(row["text"]) for cid, row in rows.items()}

        lexical: dict[str, LexicalSearch] = {"fts": fts}
        if bm25 is not None:
            lexical["bm25"] = bm25.search
        return cls(
            lexical=lexical, vectors=vectors, encoder=encoder, texts=texts, reranker=reranker
        )

    async def _lexical(
        self, query: str, cfg: RetrievalConfig, flt: ChunkFilter, timings: dict[str, float]
    ) -> tuple[list[Hit], str, list[str]]:
        primary = self.lexical.get(cfg.lexical)
        if primary is not None:
            t = time.perf_counter()
            try:
                hits = await primary(query, cfg.depth, flt)
            except Exception as exc:  # fail open to FTS (read path, SPEC §7.2)
                if cfg.lexical == "fts" or "fts" not in self.lexical:
                    raise
                logger.warning(
                    "lexical backend failed; falling back to FTS",
                    extra={"backend": cfg.lexical, "error": type(exc).__name__},
                )
            else:
                timings[cfg.lexical] = (time.perf_counter() - t) * 1000
                return hits, cfg.lexical, []
        if "fts" not in self.lexical:
            raise LookupError(f"lexical backend {cfg.lexical!r} is not configured")
        t = time.perf_counter()
        hits = await self.lexical["fts"](query, cfg.depth, flt)
        timings["fts"] = (time.perf_counter() - t) * 1000
        return hits, "fts", ([] if cfg.lexical == "fts" else [FTS_FALLBACK])

    async def retrieve(
        self, query: str, cfg: RetrievalConfig, flt: ChunkFilter | None = None
    ) -> RetrievalResult:
        flt = flt or ChunkFilter()
        timings: dict[str, float] = {}
        routes: dict[str, list[Hit]] = {}
        degraded: list[str] = []
        backend: str | None = None

        def lap(stage: str, start: float) -> None:
            timings[stage] = (time.perf_counter() - start) * 1000

        if cfg.mode in ("lexical", "hybrid"):
            routes["lexical"], backend, degraded = await self._lexical(query, cfg, flt, timings)
        if cfg.mode in ("dense", "hybrid"):
            t = time.perf_counter()
            qvec = self.encoder.encode([cfg.query_prefix + query])[0]
            lap("embed", t)
            t = time.perf_counter()
            routes["dense"] = await self.vectors.search(qvec, cfg.depth, flt)
            lap("ann", t)

        if cfg.mode == "hybrid":
            t = time.perf_counter()
            fused = rrf(routes, cfg.weights, cfg.rrf_k)
            lap("fuse", t)
        else:
            name = "lexical" if cfg.mode == "lexical" else "dense"
            fused = _single(name, routes[name])

        if cfg.rerank:
            if self.reranker is None:
                raise ValueError("rerank requested but no reranker configured")
            t = time.perf_counter()
            head = await self._rerank(self.reranker, query, fused[: cfg.rerank_candidates])
            fused = head + fused[cfg.rerank_candidates :]  # the tail keeps its fused order
            lap("rerank", t)
        timings["total"] = sum(timings.values())
        return RetrievalResult(fused[: cfg.top_k], timings, degraded, backend)

    async def _rerank(
        self, reranker: Reranker, query: str, candidates: list[Retrieved]
    ) -> list[Retrieved]:
        texts = await self.texts([c.chunk_id for c in candidates])
        ordered = [c for c in candidates if c.chunk_id in texts]
        scores = await asyncio.to_thread(
            reranker.score, query, [texts[c.chunk_id] for c in ordered]
        )
        pairs = sorted(zip(scores, ordered, strict=True), key=lambda p: (-p[0], p[1].chunk_id))
        return [
            Retrieved(c.chunk_id, c.item_id, s, {**c.ranks, "rerank": i})
            for i, (s, c) in enumerate(pairs, start=1)
        ]
