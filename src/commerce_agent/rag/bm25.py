"""In-process Okapi BM25: the lexical route of FR-K2 (ADR-0014, owner decision 2026-11-28).

E3 showed that Postgres ``ts_rank`` (no IDF) is both the weakest lexical ranker and the
slowest stage (about 0.6 s over 370k windows), while exact BM25 in process takes about
3 ms and ranks better. This module serves that BM25:

* :class:`BM25Index` -- ``k1 = 1.2``, ``b = 0.75``, Lucene-style IDF. Tokenization:
  lower-case ``[a-z0-9]+``, a short English stopword list, no stemming. Filters are the
  same as the SQL ones (:class:`ChunkFilter`), applied as vectorized masks.
* :class:`BM25Lexical` -- one index snapshot per chunking strategy, tied to a checksum of
  the chunk set in Postgres (:func:`store.chunk_set_checksum`). :meth:`BM25Lexical.refresh`
  detects a stale snapshot and rebuilds it; while no fresh snapshot exists,
  :meth:`BM25Lexical.search` raises :class:`LexicalUnavailableError` and the retriever falls
  back to Postgres FTS (degraded, SPEC §7.2).
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import asyncpg
import numpy as np
import numpy.typing as npt
from scipy import sparse

from commerce_agent.rag import store
from commerce_agent.rag.chunking import Strategy
from commerce_agent.rag.index import ChunkFilter, ChunkMeta, Hit

TOKENIZER_VERSION = "t1"  # bump when tokenize() or STOPWORDS change
_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class LexicalUnavailableError(RuntimeError):
    """The in-process lexical index cannot serve (not built yet, stale, or failed)."""


@dataclass
class BM25Index:
    meta: Sequence[ChunkMeta]
    matrix: sparse.csc_matrix  # (n_docs, n_terms) BM25 term weights, ready to sum
    vocab: dict[str, int]
    k1: float = 1.2
    b: float = 0.75
    _kind: npt.NDArray[np.int16] = field(init=False, repr=False)
    _kinds: dict[str, int] = field(init=False, repr=False)
    _price: npt.NDArray[np.float64] = field(init=False, repr=False)
    _category_rows: dict[str, npt.NDArray[np.int64]] = field(init=False, repr=False)
    _rows: dict[str, int] = field(init=False, repr=False)
    _strategies: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._kinds = {}
        self._kind = np.array(
            [self._kinds.setdefault(m.kind, len(self._kinds)) for m in self.meta], dtype=np.int16
        )
        self._price = np.array(
            [np.nan if m.price is None else m.price for m in self.meta], dtype=np.float64
        )
        by_category: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(self.meta):
            for c in set(m.category_path):
                by_category[c].append(i)
        self._category_rows = {c: np.asarray(r, dtype=np.int64) for c, r in by_category.items()}
        self._rows = {m.chunk_id: i for i, m in enumerate(self.meta)}
        self._strategies = frozenset(m.strategy for m in self.meta)

    @property
    def identity(self) -> str:
        return f"bm25:k1={self.k1}:b={self.b}:{TOKENIZER_VERSION}"

    @classmethod
    def build(
        cls, meta: Sequence[ChunkMeta], texts: Sequence[str], k1: float = 1.2, b: float = 0.75
    ) -> BM25Index:
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                cols.append(vocab.setdefault(tok, len(vocab)))
                rows.append(i)
        tf = sparse.coo_matrix(
            (
                np.ones(len(rows), dtype=np.float32),
                (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
            ),
            shape=(len(texts), len(vocab)),
        ).tocsr()
        tf.sum_duplicates()
        n_docs = max(1, len(texts))
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avg = float(doc_len.mean()) if len(doc_len) and doc_len.mean() > 0 else 1.0
        df = np.bincount(tf.indices, minlength=len(vocab))
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        coo = tf.tocoo()
        norm = k1 * (1 - b + b * doc_len[coo.row] / avg)
        weights = coo.data * (k1 + 1) / (coo.data + norm) * idf[coo.col]
        matrix = sparse.csc_matrix((weights.astype(np.float32), (coo.row, coo.col)), shape=tf.shape)
        return cls(meta=meta, matrix=matrix, vocab=vocab, k1=k1, b=b)

    def mask(self, flt: ChunkFilter) -> npt.NDArray[np.bool_]:
        """The rows :meth:`ChunkFilter.sql` would select (same semantics, vectorized)."""
        n = len(self.meta)
        if self._strategies - {flt.strategy}:
            raise ValueError(f"index holds {sorted(self._strategies)}, filter asks {flt.strategy}")
        out = np.ones(n, dtype=bool)
        if flt.kinds is not None:
            codes = [self._kinds[k] for k in flt.kinds if k in self._kinds]
            out &= np.isin(self._kind, codes)
        if flt.category is not None:
            in_cat = np.zeros(n, dtype=bool)
            rows = self._category_rows.get(flt.category)
            if rows is not None:
                in_cat[rows] = True
            out &= in_cat
        with np.errstate(invalid="ignore"):  # NaN price never matches a price filter
            if flt.price_min is not None:
                out &= self._price >= flt.price_min
            if flt.price_max is not None:
                out &= self._price <= flt.price_max
        if flt.exclude_chunk_ids:
            rows_ex = [self._rows[c] for c in flt.exclude_chunk_ids if c in self._rows]
            out[rows_ex] = False
        return out

    def scores(self, query: str) -> npt.NDArray[np.float32]:
        cols = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not cols:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return np.asarray(self.matrix[:, cols].sum(axis=1), dtype=np.float32).ravel()

    def search(self, query: str, k: int, allowed: npt.NDArray[np.bool_]) -> list[Hit]:
        s = np.where(allowed, self.scores(query), -np.inf)
        positive = int(((s > 0) & allowed).sum())
        k = min(k, positive)
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        order = sorted(top.tolist(), key=lambda i: (-float(s[i]), self.meta[i].chunk_id))
        return [Hit(self.meta[i].chunk_id, self.meta[i].item_id, float(s[i])) for i in order]

    def search_filtered(self, query: str, k: int, flt: ChunkFilter) -> list[Hit]:
        return self.search(query, k, self.mask(flt))


@dataclass(frozen=True, slots=True)
class BM25Snapshot:
    strategy: Strategy
    checksum: str  # store.chunk_set_checksum at build time
    index: BM25Index
    build_s: float


class BM25Lexical:
    """Per-strategy BM25 snapshots, each tied to the checksum of the chunk set it indexes."""

    def __init__(self, *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._snaps: dict[Strategy, BM25Snapshot] = {}
        self._locks: dict[Strategy, asyncio.Lock] = defaultdict(asyncio.Lock)

    def snapshot(self, strategy: Strategy) -> BM25Snapshot | None:
        return self._snaps.get(strategy)

    def ready(self, strategy: Strategy) -> bool:
        return strategy in self._snaps

    def install(self, snap: BM25Snapshot) -> None:
        self._snaps[snap.strategy] = snap

    def invalidate(self, strategy: Strategy) -> None:
        self._snaps.pop(strategy, None)

    async def is_fresh(self, conn: asyncpg.Connection, strategy: Strategy) -> bool:
        snap = self._snaps.get(strategy)
        return snap is not None and snap.checksum == await store.chunk_set_checksum(conn, strategy)

    async def refresh(self, conn: asyncpg.Connection, strategy: Strategy) -> bool:
        """Rebuild if missing or stale; returns True when it rebuilt.

        A stale snapshot is dropped *before* the rebuild, so searches use the Postgres FTS
        fallback instead of returning chunk IDs that may no longer exist.
        """
        async with self._locks[strategy]:
            if await self.is_fresh(conn, strategy):
                return False
            self.invalidate(strategy)
            t0 = time.perf_counter()
            checksum, meta, texts = await store.load_chunk_texts(conn, strategy)
            index = await asyncio.to_thread(BM25Index.build, meta, texts, self.k1, self.b)
            self.install(BM25Snapshot(strategy, checksum, index, time.perf_counter() - t0))
            return True

    async def search(self, query: str, k: int, flt: ChunkFilter) -> list[Hit]:
        snap = self._snaps.get(flt.strategy)
        if snap is None:
            raise LexicalUnavailableError(f"BM25 index for strategy '{flt.strategy}' is not ready")
        return snap.index.search_filtered(query, k, flt)
