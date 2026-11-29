"""FR-K5 retrieval re-run on the human-checked questions (P3b step 3, ADR-0014; no LLM).

Reads the owner's decisions from ``data/private/fr-k5/human_check.csv``, keeps the
``accept`` and ``edit`` rows (edited text replaces the draft), and compares the two
retrieval candidates on the **answerable** checked questions, windows only:

* default:   BM25 top 100 -> cross-encoder on the top 20
* contender: BM25 + dense RRF (weights BM25 1, dense 0.5, tuned on E3 dev; not re-tuned
  here, so every checked question is a test question) -> cross-encoder on the top 20

plus the first stages alone for context. Metrics per question:

* item level, as in E3: rank of the question's item (strict) and of any item in its title
  group (lenient) -> Recall@k, MRR, nDCG@10;
* evidence level: rank of the first window that contains an evidence quote ->
  ``evidence_recall@8`` (the answer prompt gets 8 windows) and ``evidence_mrr``.

Paired bootstrap CIs of contender minus default, overall and by question type (named /
unnamed). Per-question ranks (IDs only) are committed; question text stays private.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from commerce_agent.common.config import get_settings
from commerce_agent.common.embedding import SentenceTransformerEncoder, TextEncoder
from commerce_agent.common.logging import configure_logging
from commerce_agent.experiments import runinfo
from commerce_agent.rag import store
from commerce_agent.rag.bm25 import BM25Index
from commerce_agent.rag.eval.e3 import (
    first_rank,
    hybrid_hits,
    item_list,
    per_query_metrics,
    reranked,
)
from commerce_agent.rag.eval.labels import group_members
from commerce_agent.rag.eval.questions import (
    PRIVATE_DIR,
    Question,
    question_from_row,
    read_jsonl_gz,
    write_jsonl_gz,
)
from commerce_agent.rag.index import ChunkFilter, Hit, PgVectorIndex
from commerce_agent.rag.rerank import CrossEncoderReranker, Reranker
from commerce_agent.rec.eval.bootstrap import bootstrap_mean, paired_difference

logger = logging.getLogger(__name__)

DEPTH = 100
CE_DEPTH = 20
EF_SEARCH = 100
BM25_DENSE_WEIGHTS = (1.0, 0.5)  # E3 dev tuning, docs/results/e3/02e08ec68b0e
DEFAULT_ARM = "bm25+ce@20:window"
CONTENDER_ARM = "bm25+dense+ce@20:window"
ARMS = ("bm25:window", "dense:window", "bm25+dense:window", DEFAULT_ARM, CONTENDER_ARM)
CONTEXT_WINDOWS = 8
METRICS = (
    "recall@1",
    "recall@5",
    "recall@10",
    "mrr",
    "ndcg@10",
    "lenient_recall@10",
    "evidence_recall@8",
    "evidence_mrr",
)
N_BOOT = 1000
SEED = 20261129
DECISIONS = frozenset({"accept", "edit", "reject", ""})
RESULTS_ROOT = Path("docs/results/fr-k5-retrieval")


# --------------------------------------------------------------------------- human check


class CheckFileError(ValueError):
    """The human-check CSV has rows Claude cannot interpret (reported back to the owner)."""


@dataclass(frozen=True, slots=True)
class CheckResult:
    checked: list[Question]  # accept + edit, edits applied
    counts: dict[str, int]  # decision -> rows (by type)
    edited_fields: dict[str, int]


def apply_check(rows: Sequence[Mapping[str, str]], eval_set: Sequence[Question]) -> CheckResult:
    by_qid = {q.qid: q for q in eval_set}
    problems: list[str] = []
    checked: list[Question] = []
    counts: dict[str, int] = {}
    edited = {"question": 0, "answer": 0}
    for r in rows:
        qid = (r.get("qid") or "").strip()
        decision = (r.get("decision") or "").strip().lower()
        row = r.get("row", "?")
        if qid not in by_qid:
            problems.append(f"row {row}: unknown qid {qid!r}")
            continue
        if decision not in DECISIONS:
            problems.append(f"row {row}: decision {decision!r} is not accept / edit / reject")
            continue
        q = by_qid[qid]
        key = f"{decision or 'unchecked'}:{q.qtype}"
        counts[key] = counts.get(key, 0) + 1
        if decision in ("", "reject"):
            continue
        new_q = (r.get("edited_question") or "").strip()
        new_a = (r.get("edited_answer") or "").strip()
        if decision == "edit":
            if not new_q and not new_a:
                problems.append(f"row {row}: 'edit' without edited_question or edited_answer")
                continue
            if new_a and q.qtype == "unanswerable":
                problems.append(f"row {row}: an unanswerable row has no answer to edit")
                continue
            edited["question"] += int(bool(new_q))
            edited["answer"] += int(bool(new_a))
            q = replace(q, question=new_q or q.question, answer=new_a or q.answer)
        checked.append(q)
    if problems:
        raise CheckFileError("; ".join(problems))
    return CheckResult(checked, dict(sorted(counts.items())), edited)


def read_check_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- metrics


def evidence_rank(hits: Sequence[Hit], evidence: set[str]) -> int:
    for i, h in enumerate(hits, start=1):
        if h.chunk_id in evidence:
            return i
    return 0


def question_metrics(
    q: Question, hits: Sequence[Hit], groups: Mapping[str, set[str]]
) -> tuple[dict[str, float], dict[str, int]]:
    items = item_list(hits)
    rank = first_rank(items, {q.item_id})
    lenient = first_rank(items, groups.get(q.title_group, set()) | {q.item_id})
    ev = evidence_rank(hits, set(q.evidence_windows))
    m = per_query_metrics(rank, lenient)
    m["evidence_recall@8"] = float(0 < ev <= CONTEXT_WINDOWS)
    m["evidence_mrr"] = 1.0 / ev if ev else 0.0
    return m, {"item": rank, "evidence": ev}


def arm_hits(
    bm25: Sequence[Hit], dense: Sequence[Hit], ce: Mapping[str, float]
) -> dict[str, list[Hit]]:
    fused = hybrid_hits(bm25, dense, BM25_DENSE_WEIGHTS)
    return {
        "bm25:window": list(bm25),
        "dense:window": list(dense),
        "bm25+dense:window": fused,
        DEFAULT_ARM: reranked(bm25, ce, CE_DEPTH),
        CONTENDER_ARM: reranked(fused, ce, CE_DEPTH),
    }


def ce_pool(bm25: Sequence[Hit], dense: Sequence[Hit]) -> list[str]:
    fused = hybrid_hits(bm25, dense, BM25_DENSE_WEIGHTS)
    return list(dict.fromkeys(h.chunk_id for h in [*bm25[:CE_DEPTH], *fused[:CE_DEPTH]]))


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(records), "arms": {}, "contender_minus_default": {}}
    if not records:
        return out
    for arm in ARMS:
        out["arms"][arm] = {
            m: bootstrap_mean(
                np.array([r["metrics"][arm][m] for r in records]), n_boot=N_BOOT, seed=SEED
            ).as_dict()
            for m in METRICS
        }
    for m in METRICS:
        a = np.array([r["metrics"][CONTENDER_ARM][m] for r in records])
        b = np.array([r["metrics"][DEFAULT_ARM][m] for r in records])
        d = paired_difference(a, b, n_boot=N_BOOT, seed=SEED).as_dict()
        d["identical"] = int(np.sum(a == b))
        out["contender_minus_default"][m] = d
    return out


# --------------------------------------------------------------------------- run


async def run(
    checked: Sequence[Question],
    *,
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
) -> dict[str, Any]:
    s = get_settings()
    conn = await store.connect(
        s.postgres_dsn_asyncpg,
        connect_timeout_s=s.db_connect_timeout_s,
        command_timeout_s=s.db_statement_timeout_s,
    )
    try:
        items = await store.fetch_item_docs(conn)
        checksum, meta, texts = await store.load_chunk_texts(conn, "window")
        index = BM25Index.build(meta, texts)
        text_of = {m.chunk_id: t for m, t in zip(meta, texts, strict=True)}
        groups = group_members(items)
        encoder = encoder or SentenceTransformerEncoder()
        reranker = reranker or CrossEncoderReranker()
        ann = PgVectorIndex(conn, ef_search=EF_SEARCH)
        flt = ChunkFilter("window")
        mask = index.mask(flt)
        answerable = [q for q in checked if q.qtype != "unanswerable"]
        qvecs = encoder.encode([q.question or " " for q in answerable] or [" "])
        records: list[dict[str, Any]] = []
        for i, q in enumerate(answerable):
            bm25 = index.search(q.question, DEPTH, mask)
            dense = await ann.search(qvecs[i], DEPTH, flt)
            pool = ce_pool(bm25, dense)
            ce = dict(
                zip(pool, reranker.score(q.question, [text_of[c] for c in pool]), strict=True)
            )
            metrics: dict[str, dict[str, float]] = {}
            ranks: dict[str, dict[str, int]] = {}
            for arm, hits in arm_hits(bm25, dense, ce).items():
                metrics[arm], ranks[arm] = question_metrics(q, hits, groups)
            records.append({"qid": q.qid, "qtype": q.qtype, "metrics": metrics, "ranks": ranks})
            if i % 50 == 0:
                logger.info("k5 retrieval", extra={"done": i, "of": len(answerable)})
    finally:
        await conn.close()
    return {
        "chunk_set_checksum": checksum,
        "records": records,
        "overall": summarize(records),
        "by_type": {
            t: summarize([r for r in records if r["qtype"] == t]) for t in ("named", "unnamed")
        },
    }


def _fmt(iv: Mapping[str, float]) -> str:
    return f"{iv['mean']:.3f} [{iv['ci_low']:.3f}, {iv['ci_high']:.3f}]"


def _diff(iv: Mapping[str, float]) -> str:
    sig = " *" if iv["ci_low"] > 0 or iv["ci_high"] < 0 else ""
    return f"{iv['mean']:+.3f} [{iv['ci_low']:+.3f}, {iv['ci_high']:+.3f}]{sig}"


def render_report(res: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    lines = [
        "# FR-K5 retrieval re-run on the human-checked questions",
        "",
        f"Commit `{meta['git_commit']}`{' (dirty)' if meta['git_dirty'] else ''}, generated "
        f"{meta['generated_at']}. No LLM calls. Questions: drafted by Claude (FR-K5), checked by "
        "the owner; only `accept` / `edit` answerable rows are used. Windows only; BM25 + dense "
        f"weights {BM25_DENSE_WEIGHTS} fixed from E3 dev (not re-tuned).",
        "",
        "## Human check",
        "",
        "| Decision : type | Rows |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in meta["check_counts"].items()],
        "",
        f"Edited fields: {meta['edited_fields']}.",
        "",
    ]
    for title, block in [("All answerable", res["overall"])] + [
        (f"Type: {t}", res["by_type"][t]) for t in ("named", "unnamed")
    ]:
        lines += [f"## {title} (n = {block['n']})", ""]
        if not block["n"]:
            lines += ["No questions.", ""]
            continue
        lines += [
            "| Arm | nDCG@10 | Recall@10 | MRR | Evidence recall@8 | Evidence MRR |",
            "|---|---|---|---|---|---|",
        ]
        for arm in ARMS:
            a = block["arms"][arm]
            label = arm + (" (default)" if arm == DEFAULT_ARM else "")
            label += " (contender)" if arm == CONTENDER_ARM else ""
            lines.append(
                f"| {label} | {_fmt(a['ndcg@10'])} | {_fmt(a['recall@10'])} | {_fmt(a['mrr'])} | "
                f"{_fmt(a['evidence_recall@8'])} | {_fmt(a['evidence_mrr'])} |"
            )
        lines += ["", "Contender minus default (paired bootstrap, 95% CI; * = excludes 0):", ""]
        lines += ["| Metric | Difference | Identical |", "|---|---|---|"]
        for m, d in block["contender_minus_default"].items():
            lines.append(f"| {m} | {_diff(d)} | {d['identical']} / {block['n']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-file", type=Path, default=PRIVATE_DIR / "human_check.csv")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    configure_logging(get_settings().log_level, "console")
    eval_set = [question_from_row(r) for r in read_jsonl_gz(PRIVATE_DIR / "eval_set.jsonl.gz")]
    result = apply_check(read_check_csv(args.check_file), eval_set)
    print(f"human check: {result.counts}; edited {result.edited_fields}")
    checked_sha = write_jsonl_gz(
        (asdict(q) for q in result.checked), PRIVATE_DIR / "checked.jsonl.gz"
    )
    if args.validate_only:
        return
    res = asyncio.run(run(result.checked))
    commit, dirty = runinfo.commit_and_dirty()
    meta = {
        "generated_at": runinfo.utc_now(),
        "git_commit": commit,
        "git_dirty": dirty,
        "check_counts": result.counts,
        "edited_fields": result.edited_fields,
        "checked_sha256": checked_sha,
        "llm_used": False,
    }
    out = RESULTS_ROOT / (commit + ("-dirty" if dirty else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(res | {"meta": meta}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(render_report(res, meta), encoding="utf-8")
    print(f"FR-K5 retrieval written to {out}")


if __name__ == "__main__":
    main()
