"""FR-K2 / FR-K3 retrieval logic and the E3 label and metric helpers (offline)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import numpy as np
import pytest

from commerce_agent.common.embedding import HashingEncoder
from commerce_agent.rag.bm25 import (
    BM25Index,
    BM25Lexical,
    BM25Snapshot,
    LexicalUnavailableError,
    tokenize,
)
from commerce_agent.rag.chunking import ItemDoc, chunk_by_kind
from commerce_agent.rag.eval.e3 import first_rank, item_list, per_query_metrics, reranked
from commerce_agent.rag.eval.labels import build_labels, candidate_sentences, title_group
from commerce_agent.rag.index import ChunkFilter, ChunkMeta, Hit, InMemoryVectorIndex
from commerce_agent.rag.rerank import OverlapReranker
from commerce_agent.rag.retrieval import FTS_FALLBACK, RetrievalConfig, Retriever, rrf

ENC = HashingEncoder(dim_=64)

DOCS = {
    "c1": ("I1", "turbo kart racing with four player split screen"),
    "c2": ("I2", "relaxing puzzle game with rotating blocks"),
    "c3": ("I3", "space shooter with asteroids and lasers"),
    "c4": ("I1", "review: the kart steering drifts after a week"),
    "c5": ("I4", "racing wheel accessory for kart games"),
}


META = [ChunkMeta(cid, item, "kind", "title") for cid, (item, _) in DOCS.items()]
TEXTS = [t for _, t in DOCS.values()]


class FtsSpy:
    """Stand-in for Postgres FTS: same ranking as BM25 here, but counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.index = BM25Index.build(META, TEXTS)

    async def __call__(self, query: str, k: int, flt: ChunkFilter) -> list[Hit]:
        self.calls += 1
        return self.index.search_filtered(query, k, flt)


def _retriever(
    reranker: OverlapReranker | None = None,
    bm25: BM25Lexical | None = None,
    fts: FtsSpy | None = None,
) -> Retriever:
    vec_index = InMemoryVectorIndex(META, ENC.encode(TEXTS))
    if bm25 is None:
        bm25 = BM25Lexical()
        bm25.install(BM25Snapshot("kind", "test", BM25Index.build(META, TEXTS), 0.0))

    async def lookup(ids: Sequence[str]) -> dict[str, str]:
        return {i: DOCS[i][1] for i in ids}

    return Retriever(
        lexical={"bm25": bm25.search, "fts": fts or FtsSpy()},
        vectors=vec_index,
        encoder=ENC,
        texts=lookup,
        reranker=reranker,
    )


def test_FR_K2_rrf_is_weighted_and_deterministic() -> None:
    a = [Hit("x", "I1", 9), Hit("y", "I2", 8)]
    b = [Hit("y", "I2", 1), Hit("z", "I3", 0.5)]
    fused = rrf({"lexical": a, "dense": b}, {"lexical": 1, "dense": 1}, k=60)
    assert [r.chunk_id for r in fused] == ["y", "x", "z"]
    assert fused[0].ranks == {"lexical": 2, "dense": 1}
    only_dense = rrf({"lexical": a, "dense": b}, {"lexical": 0, "dense": 1}, k=60)
    assert [r.chunk_id for r in only_dense] == ["y", "z"]
    tie = rrf(
        {"lexical": [Hit("b", "I", 1)], "dense": [Hit("a", "I", 1)]},
        {"lexical": 1, "dense": 1},
        60,
    )
    assert [r.chunk_id for r in tie] == ["a", "b"]


@pytest.mark.parametrize("mode", ["lexical", "dense", "hybrid"])
def test_FR_K2_retriever_modes_report_stage_timings(mode: str) -> None:
    res = asyncio.run(_retriever().retrieve("kart racing", RetrievalConfig(mode=mode, depth=5)))  # type: ignore[arg-type]
    assert res.chunks, mode
    expected = {
        "lexical": {"bm25"},
        "dense": {"embed", "ann"},
        "hybrid": {"bm25", "embed", "ann", "fuse"},
    }
    assert expected[mode] <= set(res.timings_ms) and "total" in res.timings_ms
    assert res.degraded == [] and "fts" not in res.timings_ms
    if mode != "dense":  # both chunks containing "kart" and "racing" lead
        assert {c.item_id for c in res.chunks[:2]} == {"I1", "I4"}


def test_FR_K2_filters_and_exclusions_apply_to_both_routes() -> None:
    cfg = RetrievalConfig(mode="hybrid", depth=5)
    flt = ChunkFilter("kind", exclude_chunk_ids=("c1", "c4"))
    res = asyncio.run(_retriever().retrieve("kart racing", cfg, flt))
    assert all(c.item_id != "I1" for c in res.chunks)


def test_FR_K3_rerank_reorders_head_and_keeps_tail() -> None:
    cfg = RetrievalConfig(mode="hybrid", depth=5, rerank=True, rerank_candidates=2, top_k=5)
    res = asyncio.run(_retriever(OverlapReranker()).retrieve("kart steering drifts", cfg))
    assert "rerank" in res.timings_ms
    assert res.chunks[0].chunk_id == "c4"  # best token overlap moved to the top
    assert all("rerank" in c.ranks for c in res.chunks[:2])
    assert all("rerank" not in c.ranks for c in res.chunks[2:])
    assert len(res.chunks) > 2  # tail kept below the reranked head


def test_FR_K3_rerank_without_reranker_is_an_error() -> None:
    with pytest.raises(ValueError, match="reranker"):
        asyncio.run(_retriever().retrieve("x", RetrievalConfig(rerank=True)))


def test_FR_K5_bm25_prefers_rare_terms() -> None:
    meta = [ChunkMeta(f"c{i}", f"I{i}", "kind", "title") for i in range(3)]
    texts = ["game game game controller", "game with asteroids", "game"]
    index = BM25Index.build(meta, texts)
    hits = index.search("asteroids game", 3, np.ones(3, dtype=bool))
    assert hits[0].chunk_id == "c1"
    assert tokenize("The Kart, and a WHEEL") == ["kart", "wheel"]


def test_FR_K5_item_level_metrics() -> None:
    hits = [Hit("a", "I1", 1), Hit("b", "I1", 1), Hit("c", "I2", 1), Hit("d", "I3", 1)]
    items = item_list(hits)
    assert items == ["I1", "I2", "I3"]
    assert first_rank(items, {"I2"}) == 2 and first_rank(items, {"I9"}) == 0
    m = per_query_metrics(2, 1)
    assert m["recall@1"] == 0 and m["recall@5"] == 1 and m["mrr"] == 0.5
    assert m["ndcg@10"] == pytest.approx(1 / np.log2(3))
    assert m["lenient_mrr"] == 1.0


def test_FR_K3_e3_rerank_helper_matches_retriever_semantics() -> None:
    hits = [Hit("a", "I1", 3), Hit("b", "I2", 2), Hit("c", "I3", 1)]
    out = reranked(hits, {"a": 0.1, "b": 0.9}, depth=2)
    assert [h.chunk_id for h in out] == ["b", "a", "c"]


def _item(i: int, description: str, title: str = "") -> ItemDoc:
    return ItemDoc(
        f"I{i}",
        title or f"Game {i}",
        description,
        {"bullets": []},
        ("Video Games", "PC"),
        None,
        None,
    )


def test_FR_K5_labels_use_unique_sentences_and_exclude_source_chunks() -> None:
    shared = "This sentence appears in two different items of the catalog today."
    items = [
        _item(
            0,
            f"{shared} Race fast karts across twelve colorful tracks with your friends tonight.",
            title="Turbo Kart",
        ),
        _item(1, shared),
        _item(2, "Solve hundreds of rotating block puzzles in a calm and relaxing garden setting."),
    ]
    chunks = {
        "kind": {it.item_id: [(c.chunk_id, c.text) for c in chunk_by_kind(it, [])] for it in items}
    }
    queries, stats = build_labels(items, chunks, n_items=10, seed=1)
    assert stats["items_with_unique_sentence"] == 2  # item 1 only has the shared sentence
    targets = {q.target for q in queries}
    assert targets == {"I0", "I2"}
    meta_q = next(q for q in queries if q.qid == "m-I0")
    assert meta_q.query.startswith("Race fast karts")
    held = next(q for q in queries if q.qid == "h-I0")
    assert "kart" not in held.query.lower()  # title word removed
    assert held.exclude["kind"] == ("I0:kind:description:0",)
    assert {q.split for q in queries} <= {"dev", "test"}


def test_FR_K5_label_helpers() -> None:
    assert title_group("Turbo Kart (PS4) - PlayStation 4 Standard Edition") == "turbo kart 4"
    assert candidate_sentences(_item(0, "Too short. " + "word " * 30)) == []


def test_FR_K3_non_finite_reranker_scores_fail_loudly() -> None:
    from commerce_agent.rag.rerank import RerankerError, check_finite

    assert check_finite([1.0, -2.5], "ok") == [1.0, -2.5]
    with pytest.raises(RerankerError, match="1 of 2"):
        check_finite([1.0, float("nan")], "broken")


def test_FR_K3_realign_copies_misaligned_tensors() -> None:
    torch = pytest.importorskip("torch")
    from commerce_agent.common.embedding import realign_parameters

    module = torch.nn.Linear(4, 2)
    base = torch.zeros(4 * 2 + 1, dtype=torch.float32)
    module.weight.data = base[1:].view(2, 4)  # offset by one float: not 64-byte aligned
    assert realign_parameters(module) >= 1
    assert module.weight.data_ptr() % 4 == 0 and module.weight.is_contiguous()


# --------------------------------------------------------------- BM25 route + FTS fallback


def test_FR_K2_bm25_not_ready_falls_back_to_fts_and_reports_degraded() -> None:
    fts = FtsSpy()
    retr = _retriever(bm25=BM25Lexical(), fts=fts)  # no snapshot installed
    res = asyncio.run(retr.retrieve("kart racing", RetrievalConfig(mode="hybrid", depth=5)))
    assert fts.calls == 1
    assert res.degraded == [FTS_FALLBACK] and res.lexical_backend == "fts"
    assert "fts" in res.timings_ms and "bm25" not in res.timings_ms
    assert {c.item_id for c in res.chunks[:2]} == {"I1", "I4"}


def test_FR_K2_bm25_failure_falls_back_to_fts() -> None:
    class Broken(BM25Lexical):
        async def search(self, query: str, k: int, flt: ChunkFilter) -> list[Hit]:
            raise MemoryError("simulated")

    fts = FtsSpy()
    res = asyncio.run(
        _retriever(bm25=Broken(), fts=fts).retrieve("kart", RetrievalConfig(mode="lexical"))
    )
    assert fts.calls == 1 and res.degraded == [FTS_FALLBACK]


def test_FR_K2_healthy_bm25_does_not_touch_fts() -> None:
    fts = FtsSpy()
    res = asyncio.run(_retriever(fts=fts).retrieve("kart", RetrievalConfig(mode="lexical")))
    assert fts.calls == 0 and res.lexical_backend == "bm25" and res.degraded == []


def test_FR_K2_fts_failure_is_not_swallowed() -> None:
    async def broken_fts(query: str, k: int, flt: ChunkFilter) -> list[Hit]:
        raise ConnectionError("db down")

    vec_index = InMemoryVectorIndex(META, ENC.encode(TEXTS))

    async def lookup(ids: Sequence[str]) -> dict[str, str]:
        return {}

    retr = Retriever(
        lexical={"bm25": BM25Lexical().search, "fts": broken_fts},
        vectors=vec_index,
        encoder=ENC,
        texts=lookup,
    )
    with pytest.raises(ConnectionError):
        asyncio.run(retr.retrieve("kart", RetrievalConfig(mode="lexical")))
    # Explicitly asking for FTS (the fallback) also surfaces its failure.
    with pytest.raises(ConnectionError):
        asyncio.run(retr.retrieve("kart", RetrievalConfig(mode="lexical", lexical="fts")))


def test_FR_K2_bm25_lexical_raises_when_not_ready() -> None:
    lex = BM25Lexical()
    assert not lex.ready("window")
    with pytest.raises(LexicalUnavailableError):
        asyncio.run(lex.search("kart", 5, ChunkFilter("window")))


FILTER_META = [
    ChunkMeta("w1", "I1", "window", "window", ("Video Games", "PC"), 19.99),
    ChunkMeta("w2", "I2", "window", "window", ("Video Games", "Nintendo Switch"), 39.99),
    ChunkMeta("w3", "I3", "window", "window", ("Video Games", "PC", "Accessories"), None),
    ChunkMeta("w4", "I4", "window", "review", ("Video Games",), 5.0),
]


@pytest.mark.parametrize(
    "flt",
    [
        ChunkFilter("window"),
        ChunkFilter("window", category="PC"),
        ChunkFilter("window", category="Accessories"),
        ChunkFilter("window", category="Unknown"),
        ChunkFilter("window", price_min=10),
        ChunkFilter("window", price_max=20),
        ChunkFilter("window", price_min=10, price_max=30, category="PC"),
        ChunkFilter("window", kinds=("review",)),
        ChunkFilter("window", kinds=("nope",)),
        ChunkFilter("window", exclude_chunk_ids=("w1", "missing")),
    ],
)
def test_FR_K2_bm25_mask_matches_sql_filter_semantics(flt: ChunkFilter) -> None:
    """The vectorized BM25 mask selects what the reference (SQL-equivalent) mask selects."""
    texts = ["kart"] * len(FILTER_META)
    reference = InMemoryVectorIndex(FILTER_META, ENC.encode(texts)).mask(flt)
    assert BM25Index.build(FILTER_META, texts).mask(flt).tolist() == reference.tolist()


def test_FR_K2_bm25_mask_rejects_other_strategy() -> None:
    index = BM25Index.build(FILTER_META, ["kart"] * len(FILTER_META))
    with pytest.raises(ValueError, match="index holds"):
        index.mask(ChunkFilter("kind"))


def test_FR_K2_bm25_identity_names_parameters() -> None:
    index = BM25Index.build(FILTER_META, ["kart"] * len(FILTER_META))
    assert index.identity.startswith("bm25:k1=1.2:b=0.75:")
