"""``VectorIndex`` interface and implementations (ADR-0003, FR-K1/FR-K2).

* :class:`PgVectorIndex`: pgvector HNSW on ``item_chunks`` (production path).
* :class:`InMemoryVectorIndex`: exact cosine search in numpy. Unit tests use it, and E3
  uses it as the ground truth for the HNSW recall check.

Both apply the same :class:`ChunkFilter` and return the same :class:`Hit` type, so the
retriever does not care which one it has.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

import asyncpg
import numpy as np
import numpy.typing as npt

from commerce_agent.rag.chunking import Strategy

FloatMatrix = npt.NDArray[np.float32]
STRATEGIES: tuple[Strategy, ...] = ("kind", "window")


@dataclass(frozen=True, slots=True)
class ChunkFilter:
    """SQL-side filters (FR-K2). ``category`` matches any level of ``category_path``."""

    strategy: Strategy = "kind"
    kinds: tuple[str, ...] | None = None
    category: str | None = None
    price_min: float | None = None
    price_max: float | None = None
    exclude_chunk_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:  # inlined as a literal in SQL: validate
            raise ValueError(f"unknown strategy {self.strategy!r}")

    def sql(self, first_param: int) -> tuple[str, list[Any]]:
        """``WHERE`` clauses after the strategy literal, with positional parameters."""
        clauses = [f"strategy = '{self.strategy}'"]
        params: list[Any] = []

        def add(clause: str, value: Any) -> None:
            params.append(value)
            clauses.append(clause.format(p=f"${first_param + len(params) - 1}"))

        if self.kinds is not None:
            add("kind = ANY({p}::text[])", list(self.kinds))
        if self.category is not None:
            add("category_path @> ARRAY[{p}::text]", self.category)
        if self.price_min is not None:
            add("price >= {p}", Decimal(str(self.price_min)))
        if self.price_max is not None:
            add("price <= {p}", Decimal(str(self.price_max)))
        if self.exclude_chunk_ids:
            add("chunk_id <> ALL({p}::text[])", list(self.exclude_chunk_ids))
        return " AND ".join(clauses), params


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: str
    item_id: str
    score: float


class VectorIndex(Protocol):
    async def search(self, query: FloatMatrix, k: int, flt: ChunkFilter) -> list[Hit]: ...


@dataclass(frozen=True, slots=True)
class ChunkMeta:
    chunk_id: str
    item_id: str
    strategy: str
    kind: str
    category_path: tuple[str, ...] = ()
    price: float | None = None


@dataclass
class InMemoryVectorIndex:
    """Exact cosine search; vectors must be L2-normalized."""

    meta: Sequence[ChunkMeta]
    vectors: FloatMatrix
    _rows: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.meta) != len(self.vectors):
            raise ValueError("one vector per chunk")
        self._rows = {m.chunk_id: i for i, m in enumerate(self.meta)}

    def mask(self, flt: ChunkFilter) -> npt.NDArray[np.bool_]:
        excluded = set(flt.exclude_chunk_ids)
        out = np.zeros(len(self.meta), dtype=bool)
        for i, m in enumerate(self.meta):
            out[i] = (
                m.strategy == flt.strategy
                and (flt.kinds is None or m.kind in flt.kinds)
                and (flt.category is None or flt.category in m.category_path)
                and (flt.price_min is None or (m.price is not None and m.price >= flt.price_min))
                and (flt.price_max is None or (m.price is not None and m.price <= flt.price_max))
                and m.chunk_id not in excluded
            )
        return out

    def search_masked(
        self, query: FloatMatrix, k: int, allowed: npt.NDArray[np.bool_]
    ) -> list[Hit]:
        scores = self.vectors @ np.asarray(query, dtype=np.float32).reshape(-1)
        scores = np.where(allowed, scores, -np.inf)
        k = min(k, int(allowed.sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        # Deterministic order: score desc, then chunk_id.
        order = sorted(top.tolist(), key=lambda i: (-float(scores[i]), self.meta[i].chunk_id))
        return [Hit(self.meta[i].chunk_id, self.meta[i].item_id, float(scores[i])) for i in order]

    async def search(self, query: FloatMatrix, k: int, flt: ChunkFilter) -> list[Hit]:
        return self.search_masked(query, k, self.mask(flt))


class PgVectorIndex:
    """HNSW search through the partial index of the filter's strategy.

    ``hnsw.iterative_scan = relaxed_order`` (pgvector >= 0.8) keeps scanning when SQL
    filters remove candidates, so filtered queries still return ``k`` rows; results are
    re-sorted exactly afterwards because relaxed order may be slightly out of order.
    """

    def __init__(self, conn: asyncpg.Connection, *, ef_search: int = 100) -> None:
        self.conn = conn
        self.ef_search = ef_search

    async def search(self, query: FloatMatrix, k: int, flt: ChunkFilter) -> list[Hit]:
        where, params = flt.sql(first_param=3)
        # Only validated literals and $n placeholders are interpolated (ChunkFilter.sql).
        sql = (
            "SELECT chunk_id, item_id, 1 - (embedding <=> $1) AS score FROM item_chunks "
            f"WHERE {where} ORDER BY embedding <=> $1 LIMIT $2"
        )
        vec = np.asarray(query, dtype=np.float32).reshape(-1)
        async with self.conn.transaction():
            await self.conn.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}")
            await self.conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = await self.conn.fetch(sql, vec, k, *params)
        hits = [Hit(r["chunk_id"], r["item_id"], float(r["score"])) for r in rows]
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))
