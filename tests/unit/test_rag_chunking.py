"""FR-K1: chunking and the ADR-0013 review selection rule."""

from __future__ import annotations

import random

import numpy as np
import pytest

from commerce_agent.rag.chunking import (
    MIN_REVIEW_CHARS,
    ItemDoc,
    Review,
    ReviewSelector,
    chunk_by_kind,
    chunk_windows,
    select_reviews,
)
from commerce_agent.rag.index import ChunkFilter, ChunkMeta, InMemoryVectorIndex
from commerce_agent.rag.store import or_tsquery

LONG = "x" * MIN_REVIEW_CHARS


def rv(user: str, helpful: int = 0, ts: int = 0, rating: float = 5.0, text: str | None = None):
    return Review("I1", user, ts, rating, helpful, "", text or f"{LONG} {user}")


def test_FR_K1_selection_is_helpful_first_then_newer() -> None:
    reviews = [rv("a", 0, ts=1), rv("b", 3), rv("c", 0, ts=9), rv("d", 1)]
    assert [r.user_id for r in select_reviews(reviews, cap=3)] == ["b", "d", "c"]


def test_FR_K1_selection_guarantees_one_low_rated_review() -> None:
    reviews = [rv(f"u{i}", helpful=10 - i) for i in range(6)] + [rv("low", 0, rating=2.0)]
    picked = select_reviews(reviews, cap=5)
    assert len(picked) == 5
    assert picked[-1].user_id == "low"
    assert [r.user_id for r in picked[:4]] == ["u0", "u1", "u2", "u3"]


def test_FR_K1_no_swap_when_a_low_review_is_already_picked() -> None:
    reviews = [rv("top-low", 9, rating=1.0)] + [rv(f"u{i}", 5 - i) for i in range(5)]
    picked = select_reviews(reviews, cap=5)
    assert [r.user_id for r in picked] == ["top-low", "u0", "u1", "u2", "u3"]


def test_FR_K1_short_and_duplicate_reviews_are_not_eligible() -> None:
    reviews = [
        Review("I1", "short", 0, 5, 99, "", "too short"),
        rv("dup-best", 5, text=LONG + " same"),
        rv("dup-worse", 1, text=LONG + " same"),
        rv("other", 0),
    ]
    assert [r.user_id for r in select_reviews(reviews)] == ["dup-best", "other"]


def test_FR_K1_streaming_selector_matches_reference() -> None:
    rng = random.Random(3)
    reviews = []
    for i in range(3000):
        item = f"I{rng.randrange(40)}"
        text = LONG + str(rng.randrange(400))  # some duplicate texts per item
        reviews.append(
            Review(
                item,
                f"u{i}",
                rng.randrange(10**6),
                float(rng.choice([1, 2, 3, 4, 5, 5, 5])),
                rng.choice([0, 0, 0, 1, 2, 7]),
                "",
                text,
            )
        )
    selector = ReviewSelector()
    for r in reviews:
        selector.add(r)
    streamed = selector.result()
    for item in {r.item_id for r in reviews}:
        expected = select_reviews([r for r in reviews if r.item_id == item])
        assert streamed[item] == expected, item


ITEM = ItemDoc(
    item_id="B1",
    title="Turbo Kart",
    description="A racing game. " * 50,
    features={"bullets": ["Split screen", "12 tracks"], "details": {"Platform": "PC"}},
    category_path=("Video Games", "PC"),
    price=19.99,
    brand="Acme",
)


def test_FR_K1_chunk_by_kind_ids_and_kinds() -> None:
    chunks = chunk_by_kind(ITEM, [rv("a", 1), rv("b", 0)])
    assert [c.chunk_id for c in chunks] == [
        "B1:kind:title:0",
        "B1:kind:features:0",
        "B1:kind:description:0",
        "B1:kind:review:0",
        "B1:kind:review:1",
    ]
    assert "Brand: Acme" in chunks[0].text and "Platform: PC" in chunks[1].text
    assert chunks[3].meta["rating"] == 5.0 and "a" not in chunks[3].meta["ref"][:0]
    assert "user" not in chunks[3].meta  # no user ID stored, only a hash reference


def test_FR_K1_windows_cover_all_words_with_overlap() -> None:
    chunks = chunk_windows(ITEM, [rv("a")], size=40, stride=30)
    words = [c.text.split() for c in chunks]
    assert all(len(w) <= 40 for w in words)
    assert words[0][30:] == words[1][:10]  # overlap of size - stride
    total = " ".join(
        [
            ITEM.title,
            "Brand: Acme",
            "Split screen",
            "12 tracks",
            "Platform: PC",
            ITEM.description.strip(),
            f"{LONG} a",
        ]
    ).split()
    rebuilt = words[0] + [w for c in words[1:] for w in c[10:]]
    assert rebuilt == total


def test_FR_K1_chunking_is_replayable() -> None:
    a = chunk_by_kind(ITEM, [rv("a")]) + chunk_windows(ITEM, [rv("a")])
    b = chunk_by_kind(ITEM, [rv("a")]) + chunk_windows(ITEM, [rv("a")])
    assert a == b


def test_FR_K2_tsquery_tokens_cannot_inject_syntax() -> None:
    assert or_tsquery("Mario's kart & (wii) | !x:*") == "mario | s | kart | wii | x"
    assert or_tsquery("!!!") == ""


def test_FR_K2_in_memory_index_applies_filters() -> None:
    meta = [
        ChunkMeta("a", "I1", "kind", "title", ("Video Games", "PC"), 10.0),
        ChunkMeta("b", "I2", "kind", "review", ("Video Games", "Xbox"), 50.0),
        ChunkMeta("c", "I3", "window", "window", ("Video Games", "PC"), None),
    ]
    vecs = np.eye(3, dtype=np.float32)
    index = InMemoryVectorIndex(meta, vecs)
    q = np.ones(3, dtype=np.float32) / np.sqrt(3)
    assert index.mask(ChunkFilter("kind")).tolist() == [True, True, False]
    assert index.mask(ChunkFilter("kind", category="PC")).tolist() == [True, False, False]
    assert index.mask(ChunkFilter("kind", price_max=20)).tolist() == [True, False, False]
    assert index.mask(ChunkFilter("kind", kinds=("review",))).tolist() == [False, True, False]
    assert index.mask(ChunkFilter("kind", exclude_chunk_ids=("a",))).tolist() == [
        False,
        True,
        False,
    ]
    hits = index.search_masked(q, 5, index.mask(ChunkFilter("kind")))
    assert [h.chunk_id for h in hits] == ["a", "b"]  # equal scores: chunk_id order


def test_FR_K2_filter_sql_uses_placeholders_only() -> None:
    where, params = ChunkFilter("window", kinds=("review",), category="PC'; DROP", price_min=5).sql(
        3
    )
    assert "DROP" not in where and where.startswith("strategy = 'window'")
    assert params[1] == "PC'; DROP" and "$3" in where and "$5" in where
    with pytest.raises(ValueError):
        ChunkFilter("bogus")  # type: ignore[arg-type]
