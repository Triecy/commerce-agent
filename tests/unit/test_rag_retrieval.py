"""FR-K2 / FR-K3 retrieval logic and the E3 label and metric helpers (offline)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import numpy as np
import pytest

from commerce_agent.common.embedding import HashingEncoder
from commerce_agent.rag.chunking import ItemDoc, chunk_by_kind
from commerce_agent.rag.eval.bm25 import BM25Index, tokenize
from commerce_agent.rag.eval.e3 import first_rank, item_list, per_query_metrics, reranked
from commerce_agent.rag.eval.labels import build_labels, candidate_sentences, title_group
from commerce_agent.rag.index import ChunkFilter, ChunkMeta, Hit, InMemoryVectorIndex
from commerce_agent.rag.rerank import OverlapReranker
from commerce_agent.rag.retrieval import RetrievalConfig, Retriever, rrf

ENC = HashingEncoder(dim_=64)

DOCS = {
    "c1": ("I1", "turbo kart racing with four player split screen"),
    "c2": ("I2", "relaxing puzzle game with rotating blocks"),
    "c3": ("I3", "space shooter with asteroids and lasers"),
    "c4": ("I1", "review: the kart steering drifts after a week"),
    "c5": ("I4", "racing wheel accessory for kart games"),
}


def _retriever(reranker: OverlapReranker | None = None) -> Retriever:
    meta = [ChunkMeta(cid, item, "kind", "title") for cid, (item, _) in DOCS.items()]
    texts = [t for _, t in DOCS.values()]
    vec_index = InMemoryVectorIndex(meta, ENC.encode(texts))
    bm25 = BM25Index.build(meta, texts)

    async def lexical(query: str, k: int, flt: ChunkFilter) -> list[Hit]:
        return bm25.search(query, k, vec_index.mask(flt))

    async def lookup(ids: Sequence[str]) -> dict[str, str]:
        return {i: DOCS[i][1] for i in ids}

    return Retriever(
        lexical=lexical, vectors=vec_index, encoder=ENC, texts=lookup, reranker=reranker
    )


def test_FR_K2_rrf_is_weighted_and_deterministic() -> None:
    a = [Hit("x", "I1", 9), Hit("y", "I2", 8)]
    b = [Hit("y", "I2", 1), Hit("z", "I3", 0.5)]
    fused = rrf({"fts": a, "dense": b}, {"fts": 1, "dense": 1}, k=60)
    assert [r.chunk_id for r in fused] == ["y", "x", "z"]
    assert fused[0].ranks == {"fts": 2, "dense": 1}
    only_dense = rrf({"fts": a, "dense": b}, {"fts": 0, "dense": 1}, k=60)
    assert [r.chunk_id for r in only_dense] == ["y", "z"]
    tie = rrf({"fts": [Hit("b", "I", 1)], "dense": [Hit("a", "I", 1)]}, {"fts": 1, "dense": 1}, 60)
    assert [r.chunk_id for r in tie] == ["a", "b"]


@pytest.mark.parametrize("mode", ["fts", "dense", "hybrid"])
def test_FR_K2_retriever_modes_report_stage_timings(mode: str) -> None:
    res = asyncio.run(_retriever().retrieve("kart racing", RetrievalConfig(mode=mode, depth=5)))  # type: ignore[arg-type]
    assert res.chunks, mode
    expected = {
        "fts": {"fts"},
        "dense": {"embed", "ann"},
        "hybrid": {"fts", "embed", "ann", "fuse"},
    }
    assert expected[mode] <= set(res.timings_ms) and "total" in res.timings_ms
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
