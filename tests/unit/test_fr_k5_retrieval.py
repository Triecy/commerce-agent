"""FR-K5 retrieval re-run: human-check parsing, arms and metrics (offline)."""

from __future__ import annotations

import pytest

from commerce_agent.rag.eval import k5_retrieval as kr
from commerce_agent.rag.eval.questions import Question
from commerce_agent.rag.index import Hit


def _q(qid: str, qtype: str = "named", item: str = "A") -> Question:
    unans = qtype == "unanswerable"
    return Question(
        qid=qid,
        item_id=item,
        title_group=f"g-{item}",
        qtype=qtype,  # type: ignore[arg-type]
        question="original question?",
        answer="" if unans else "original answer",
        missing="m" if unans else "",
        evidence=() if unans else (("features", "a b c"),),
        evidence_windows=() if unans else (f"{item}:window:window:1",),
    )


SET = [_q("n-A"), _q("u-B", "unnamed", "B"), _q("x-C", "unanswerable", "C"), _q("n-D", item="D")]


def _row(qid: str, decision: str, eq: str = "", ea: str = "") -> dict[str, str]:
    return {
        "row": "1",
        "qid": qid,
        "decision": decision,
        "edited_question": eq,
        "edited_answer": ea,
    }


def test_FR_K5_apply_check_keeps_accept_and_edit_and_applies_edits() -> None:
    res = kr.apply_check(
        [
            _row("n-A", "Accept"),
            _row("u-B", "edit", eq="better question?"),
            _row("x-C", "reject"),
            _row("n-D", ""),
        ],
        SET,
    )
    assert [q.qid for q in res.checked] == ["n-A", "u-B"]
    assert res.checked[1].question == "better question?"
    assert res.checked[1].answer == "original answer"
    assert res.counts == {
        "accept:named": 1,
        "edit:unnamed": 1,
        "reject:unanswerable": 1,
        "unchecked:named": 1,
    }
    assert res.edited_fields == {"question": 1, "answer": 0}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_row("n-A", "maybe"), "not accept / edit / reject"),
        (_row("n-A", "edit"), "without edited_question"),
        (_row("zzz", "accept"), "unknown qid"),
        (_row("x-C", "edit", ea="an answer"), "no answer to edit"),
    ],
)
def test_FR_K5_apply_check_reports_bad_rows(row: dict[str, str], message: str) -> None:
    with pytest.raises(kr.CheckFileError, match=message):
        kr.apply_check([row], SET)


def _h(cid: str) -> Hit:
    return Hit(cid, cid.split(":")[0], 1.0)


def test_FR_K5_metrics_use_item_and_evidence_window_ranks() -> None:
    q = _q("n-A")
    hits = [_h("Z:window:window:0"), _h("A:window:window:0"), _h("A:window:window:1")]
    m, ranks = kr.question_metrics(q, hits, {"g-A": {"A", "A2"}})
    assert ranks == {"item": 2, "evidence": 3}
    assert m["recall@1"] == 0.0 and m["recall@5"] == 1.0
    assert m["evidence_recall@8"] == 1.0 and m["evidence_mrr"] == pytest.approx(1 / 3)


def test_FR_K5_lenient_rank_counts_other_editions() -> None:
    q = _q("n-A")
    hits = [_h("A2:window:window:0"), _h("A:window:window:0")]
    m, _ = kr.question_metrics(q, hits, {"g-A": {"A", "A2"}})
    assert m["lenient_recall@10"] == 1.0 and m["recall@1"] == 0.0


def test_FR_K5_arms_rerank_top20_of_their_own_first_stage() -> None:
    # D0 is BM25 rank 25 and dense rank 1: outside the BM25 top 20, first after fusion.
    bm25 = [_h(f"B{i}:window:window:0") for i in range(24)] + [_h("D0:window:window:0")]
    bm25 += [_h(f"B{i}:window:window:0") for i in range(24, 30)]
    dense = [_h(f"D{i}:window:window:0") for i in range(30)]
    pool = kr.ce_pool(bm25, dense)
    assert {c.chunk_id for c in bm25[:20]} <= set(pool) and "D0:window:window:0" in pool
    ce = dict.fromkeys(pool, 0.0) | {"B19:window:window:0": 9.0, "D0:window:window:0": 8.0}
    arms = kr.arm_hits(bm25, dense, ce)
    # Fusion puts D0 first and pushes B19 to fused rank 21, outside the contender's top 20.
    assert arms[kr.CONTENDER_ARM][0].chunk_id == "D0:window:window:0"
    assert "B19:window:window:0" not in {h.chunk_id for h in arms[kr.CONTENDER_ARM][:20]}
    assert arms[kr.DEFAULT_ARM][0].chunk_id == "B19:window:window:0"
    # In the default arm D0 is not reranked: it keeps its BM25 position in the tail.
    assert [h.chunk_id for h in arms[kr.DEFAULT_ARM][20:]] == [h.chunk_id for h in bm25[20:]]
    # A chunk found by dense only (weight 0.5) cannot enter the fused top 20 here.
    assert "D1:window:window:0" not in {h.chunk_id for h in arms[kr.CONTENDER_ARM][:20]}


def test_FR_K5_summary_reports_paired_difference_and_identical_count() -> None:
    def rec(default: float, contender: float) -> dict[str, object]:
        base = {m: 0.0 for m in kr.METRICS}
        metrics = {arm: dict(base) for arm in kr.ARMS}
        metrics[kr.DEFAULT_ARM]["ndcg@10"] = default
        metrics[kr.CONTENDER_ARM]["ndcg@10"] = contender
        return {"metrics": metrics}

    s = kr.summarize([rec(1.0, 1.0), rec(0.0, 1.0), rec(0.5, 0.5)])
    d = s["contender_minus_default"]["ndcg@10"]
    assert d["mean"] == pytest.approx(1 / 3) and d["identical"] == 2
    assert s["n"] == 3 and kr.summarize([])["n"] == 0
