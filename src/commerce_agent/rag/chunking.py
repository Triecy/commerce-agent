"""Chunking for RAG (FR-K1, ADR-0013).

Two strategies, both stored in ``item_chunks`` and compared in E3:

* ``kind``: one chunk per item field (``title``, ``features``, ``description``) plus one
  chunk per **selected** review. Field boundaries are kept, so review text can later be
  delimited as untrusted data (FR-K8).
* ``window``: the same item text concatenated (title, features, description, reviews)
  and cut into fixed-size word windows with overlap.

Review selection (ADR-0013) is deterministic and capped at ``REVIEW_CAP`` per item:

1. Eligible: stripped text of at least ``MIN_REVIEW_CHARS`` characters; for identical
   texts only the best-ranked copy counts.
2. Rank by helpful votes (desc), then **newer first** (votes accumulate with age, and 60%
   of eligible reviews have none), then user ID.
3. Take the top ``REVIEW_CAP``. If none of them is rated <= ``LOW_RATING`` and the item
   has an eligible low-rated review, the best-ranked low-rated review replaces the last
   pick, so the index always carries a critical voice when one exists.

:func:`select_reviews` is the reference implementation; :class:`ReviewSelector` gives the
same result while streaming millions of reviews with bounded memory.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

REVIEW_CAP = 5
MIN_REVIEW_CHARS = 100
LOW_RATING = 2.0
WINDOW_WORDS = 120
WINDOW_STRIDE = 90
MAX_DETAILS = 12

Strategy = Literal["kind", "window"]
Kind = Literal["title", "features", "description", "review", "window"]


@dataclass(frozen=True, slots=True)
class Review:
    item_id: str
    user_id: str
    ts_ms: int
    rating: float
    helpful: int
    title: str
    text: str

    def rank_key(self) -> tuple[int, int, str, str]:
        """Sort ascending = best first: most helpful, newest, user ID (text: total order)."""
        return (-self.helpful, -self.ts_ms, self.user_id, self.text)

    @property
    def source_ref(self) -> str:
        """Stable, non-identifying reference to the source review."""
        raw = f"{self.item_id}|{self.user_id}|{self.ts_ms}".encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def eligible(self) -> bool:
        return len(self.text.strip()) >= MIN_REVIEW_CHARS


def _is_low(r: Review) -> bool:
    return r.rating <= LOW_RATING


def select_reviews(reviews: Iterable[Review], cap: int = REVIEW_CAP) -> list[Review]:
    """Reference implementation of the ADR-0013 rule for one item (best first)."""
    best_by_text: dict[str, Review] = {}
    for r in reviews:
        if not r.eligible():
            continue
        key = r.text.strip()
        current = best_by_text.get(key)
        if current is None or r.rank_key() < current.rank_key():
            best_by_text[key] = r
    ranked = sorted(best_by_text.values(), key=Review.rank_key)
    picked = ranked[:cap]
    if picked and not any(_is_low(r) for r in picked):
        low = next((r for r in ranked[cap:] if _is_low(r)), None)
        if low is not None:
            picked[-1] = low
    return picked


RankKey = tuple[int, int, str, str]


def _insert(pool: list[tuple[RankKey, Review]], r: Review, limit: int) -> None:
    """Keep ``pool`` sorted, text-deduplicated and at most ``limit`` long."""
    key, text = r.rank_key(), r.text.strip()
    for i, (k, other) in enumerate(pool):
        if other.text.strip() == text:
            if key >= k:
                return
            del pool[i]
            break
    if len(pool) >= limit and key >= pool[-1][0]:
        return
    bisect.insort(pool, (key, r), key=lambda e: e[0])
    del pool[limit:]


class ReviewSelector:
    """Streaming version of :func:`select_reviews` for many items.

    Keeps, per item, the best ``cap + 1`` distinct-text reviews overall and the best
    ``cap + 1`` low-rated ones: everything the reference rule can pick. (One pathological
    case can differ: a low-rated review whose exact text also appears, unretained, on a
    better-ranked review with another rating.)
    """

    def __init__(self, cap: int = REVIEW_CAP) -> None:
        self.cap = cap
        self._top: dict[str, list[tuple[RankKey, Review]]] = {}
        self._low: dict[str, list[tuple[RankKey, Review]]] = {}

    def add(self, r: Review) -> None:
        if not r.eligible():
            return
        _insert(self._top.setdefault(r.item_id, []), r, self.cap + 1)
        if _is_low(r):
            _insert(self._low.setdefault(r.item_id, []), r, self.cap + 1)

    def result(self) -> dict[str, list[Review]]:
        out: dict[str, list[Review]] = {}
        for item_id in sorted(self._top):
            pool = [r for _, r in self._top[item_id]] + [r for _, r in self._low.get(item_id, [])]
            out[item_id] = select_reviews(pool, self.cap)
        return out


# --------------------------------------------------------------------------- chunks


@dataclass(frozen=True, slots=True)
class ItemDoc:
    """The item fields chunking needs (built from the ``items`` table)."""

    item_id: str
    title: str
    description: str
    features: Mapping[str, Any]
    category_path: tuple[str, ...]
    price: float | None
    brand: str | None


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    item_id: str
    strategy: Strategy
    kind: Kind
    ord: int
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict, hash=False)


def chunk_id(item_id: str, strategy: Strategy, kind: Kind, ordinal: int) -> str:
    return f"{item_id}:{strategy}:{kind}:{ordinal}"


def title_text(item: ItemDoc) -> str:
    return item.title + (f"\nBrand: {item.brand}" if item.brand else "")


def features_text(item: ItemDoc) -> str:
    parts = [str(b).strip() for b in item.features.get("bullets") or [] if str(b).strip()]
    details = item.features.get("details") or {}
    if isinstance(details, Mapping):
        for key in sorted(details)[:MAX_DETAILS]:
            value = details[key]
            if isinstance(value, str | int | float) and str(value).strip():
                parts.append(f"{key}: {value}")
    return "\n".join(parts)


def review_text(r: Review) -> str:
    title = r.title.strip()
    body = r.text.strip()
    return f"{title}\n{body}" if title else body


def _review_meta(r: Review) -> dict[str, Any]:
    return {"rating": r.rating, "helpful": r.helpful, "ts_ms": r.ts_ms, "ref": r.source_ref}


def chunk_by_kind(item: ItemDoc, reviews: Sequence[Review]) -> list[Chunk]:
    chunks: list[Chunk] = []
    fields: list[tuple[Kind, str]] = [
        ("title", title_text(item)),
        ("features", features_text(item)),
        ("description", item.description.strip()),
    ]
    for kind, text in fields:
        if text:
            chunks.append(
                Chunk(chunk_id(item.item_id, "kind", kind, 0), item.item_id, "kind", kind, 0, text)
            )
    for i, r in enumerate(reviews):
        chunks.append(
            Chunk(
                chunk_id(item.item_id, "kind", "review", i),
                item.item_id,
                "kind",
                "review",
                i,
                review_text(r),
                _review_meta(r),
            )
        )
    return chunks


def chunk_windows(
    item: ItemDoc,
    reviews: Sequence[Review],
    *,
    size: int = WINDOW_WORDS,
    stride: int = WINDOW_STRIDE,
) -> list[Chunk]:
    """Fixed-size word windows over the whole item document (same text as ``kind``)."""
    if not 0 < stride <= size:
        raise ValueError("need 0 < stride <= size")
    sections = [title_text(item), features_text(item), item.description.strip()]
    sections += [review_text(r) for r in reviews]
    words = " ".join(s for s in sections if s).split()
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        text = " ".join(words[start : start + size])
        n = len(chunks)
        chunks.append(
            Chunk(
                chunk_id(item.item_id, "window", "window", n),
                item.item_id,
                "window",
                "window",
                n,
                text,
                {"start_word": start},
            )
        )
        if start + size >= len(words):
            break
        start += stride
    return chunks
