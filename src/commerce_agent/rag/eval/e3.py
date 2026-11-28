"""Experiment E3: which retrieval is best? (FR-K2, FR-K3, FR-K5 retrieval metrics)

Protocol (ADR-0014):

1. **Labels** without paid calls (:mod:`commerce_agent.rag.eval.labels`): a seeded
   sample of items, one unique sentence each, in a ``metadata`` and a ``heldout`` set.
   Items are split 25% dev / 75% test by a hash of the item ID.
2. **Routes once, arms derived.** For every query and chunking strategy the runner
   computes Postgres FTS, pgvector HNSW, exact cosine and BM25 hits (depth 100) and the
   cross-encoder scores of the top-100 fused candidates, then derives every arm from
   those cached results. All arms are deterministic functions of the routes, so this is
   exact, not an approximation.
3. **Tune on dev, report on test.** Only the hybrid RRF weights are chosen (on dev
   nDCG@10, both sets); RRF ``k = 60`` and the reranker depth are fixed in advance.
4. **Metrics** at item level (a chunk hit counts for its item; the item list is the
   chunk list deduplicated in order): Recall@1/5/10/20, MRR, nDCG@10 (strict: target
   only) and lenient Recall@10 / MRR (any item of the target's title group). 95%
   bootstrap CIs over queries and paired differences against hybrid RRF.
5. **Latency** per stage on the real serving path (:class:`Retriever`), measured
   sequentially on a fixed subset of test queries after a warm-up.

``make eval-e3`` writes ``results.json`` (aggregates + per-query ranks, IDs only) and
``report.md`` to ``docs/results/e3/<commit>/``. Query text stays in ``data/private/e3/``.
No LLM is used.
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
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from commerce_agent.common.config import get_settings
from commerce_agent.common.embedding import SentenceTransformerEncoder, TextEncoder
from commerce_agent.common.logging import configure_logging
from commerce_agent.experiments import runinfo
from commerce_agent.rag import store
from commerce_agent.rag.chunking import Strategy
from commerce_agent.rag.eval.bm25 import BM25Index
from commerce_agent.rag.eval.labels import LabeledQuery, build_labels, group_members
from commerce_agent.rag.index import ChunkFilter, Hit, InMemoryVectorIndex, PgVectorIndex
from commerce_agent.rag.rerank import CrossEncoderReranker, Reranker
from commerce_agent.rag.retrieval import RetrievalConfig, Retrieved, Retriever, rrf
from commerce_agent.rec.eval.bootstrap import bootstrap_mean, paired_difference

logger = logging.getLogger(__name__)

STRATEGIES: tuple[Strategy, ...] = ("kind", "window")
DEPTH = 100
RRF_K = 60.0
CE_DEPTHS = (20, 50, 100)
MAIN_CE = 50
WEIGHT_GRID: tuple[tuple[float, float], ...] = ((1, 1), (1, 0.5), (0.5, 1), (1, 2), (2, 1))
KS = (1, 5, 10, 20)
PRIVATE_DIR = Path("data/private/e3")
DID_NOT_WORK_PATH = Path("docs/results/e3/did-not-work.md")


@dataclass(frozen=True, slots=True)
class E3Params:
    n_items: int = 500
    seed: int = 20261126
    n_boot: int = 1000
    latency_queries: int = 200
    ef_search: int = 100


@dataclass
class Routes:
    """Cached route outputs for one query (per strategy / variant)."""

    fts: dict[str, list[Hit]] = field(default_factory=dict)
    dense: dict[str, list[Hit]] = field(default_factory=dict)
    exact: dict[str, list[Hit]] = field(default_factory=dict)
    bm25: dict[str, list[Hit]] = field(default_factory=dict)
    dense_ef40: list[Hit] = field(default_factory=list)
    ce: dict[str, float] = field(default_factory=dict)  # chunk_id -> cross-encoder score


# --------------------------------------------------------------------------- metrics


def item_list(chunks: Sequence[Hit | Retrieved]) -> list[str]:
    return list(dict.fromkeys(c.item_id for c in chunks))


def first_rank(items: Sequence[str], relevant: set[str]) -> int:
    for i, it in enumerate(items, start=1):
        if it in relevant:
            return i
    return 0


def per_query_metrics(rank: int, lenient_rank: int) -> dict[str, float]:
    out = {f"recall@{k}": float(0 < rank <= k) for k in KS}
    out["mrr"] = 1.0 / rank if rank else 0.0
    out["ndcg@10"] = 1.0 / np.log2(rank + 1) if 0 < rank <= 10 else 0.0
    out["lenient_recall@10"] = float(0 < lenient_rank <= 10)
    out["lenient_mrr"] = 1.0 / lenient_rank if lenient_rank else 0.0
    return out


def hybrid_hits(fts: Sequence[Hit], dense: Sequence[Hit], w: tuple[float, float]) -> list[Hit]:
    fused = rrf({"fts": fts, "dense": dense}, {"fts": w[0], "dense": w[1]}, RRF_K)
    return [Hit(r.chunk_id, r.item_id, r.score) for r in fused]


def reranked(hits: Sequence[Hit], ce: Mapping[str, float], depth: int) -> list[Hit]:
    head = [h for h in hits[:depth] if h.chunk_id in ce]
    head = sorted(head, key=lambda h: (-ce[h.chunk_id], h.chunk_id))
    return [Hit(h.chunk_id, h.item_id, ce[h.chunk_id]) for h in head] + list(hits[depth:])


# --------------------------------------------------------------------------- run


@dataclass
class E3Context:
    conn: Any
    encoder: TextEncoder
    reranker: Reranker
    exact: dict[str, InMemoryVectorIndex]
    bm25: dict[str, BM25Index]
    texts: dict[str, dict[str, str]]  # strategy -> chunk_id -> text
    params: E3Params


async def compute_routes(ctx: E3Context, q: LabeledQuery, qvec: np.ndarray) -> Routes:
    """All retrieval routes for one query (no cross-encoder yet)."""
    r = Routes()
    ann = PgVectorIndex(ctx.conn, ef_search=ctx.params.ef_search)
    excl = tuple(q.exclude.get("kind", ()))
    variants: list[tuple[str, ChunkFilter]] = [
        (s, ChunkFilter(s, exclude_chunk_ids=tuple(q.exclude.get(s, ())))) for s in STRATEGIES
    ]
    variants.append(
        (
            "kind-no-reviews",
            ChunkFilter("kind", kinds=("title", "features", "description"), exclude_chunk_ids=excl),
        )
    )
    if q.category_l2:
        variants.append(
            (
                "kind-oracle-category",
                ChunkFilter("kind", category=q.category_l2, exclude_chunk_ids=excl),
            )
        )
    for name, flt in variants:
        r.fts[name] = await store.fts_search(ctx.conn, q.query, DEPTH, flt)
        r.dense[name] = await ann.search(qvec, DEPTH, flt)
        if name in STRATEGIES:
            index = ctx.exact[name]
            mask = index.mask(flt)
            r.exact[name] = index.search_masked(qvec, DEPTH, mask)
            r.bm25[name] = ctx.bm25[name].search(q.query, DEPTH, mask)
    r.dense_ef40 = await PgVectorIndex(ctx.conn, ef_search=40).search(qvec, DEPTH, variants[0][1])
    return r


def score_ce(ctx: E3Context, q: LabeledQuery, r: Routes, weights: tuple[float, float]) -> None:
    """Cross-encoder scores for every chunk a reranked arm can see (top 100 fused)."""
    for s in STRATEGIES:
        top = hybrid_hits(r.fts[s], r.dense[s], weights)[: max(CE_DEPTHS)]
        todo = [h.chunk_id for h in top if h.chunk_id not in r.ce]
        scores = ctx.reranker.score(q.query, [ctx.texts[s][c] for c in todo])
        r.ce.update(zip(todo, scores, strict=True))


def arms_for(r: Routes, w: tuple[float, float]) -> dict[str, list[Hit]]:
    out: dict[str, list[Hit]] = {}
    for s in STRATEGIES:
        sfx = "" if s == "kind" else ":window"
        hyb = hybrid_hits(r.fts[s], r.dense[s], w)
        out[f"bm25{sfx}"] = r.bm25[s]
        out[f"fts{sfx}"] = r.fts[s]
        out[f"dense{sfx}"] = r.dense[s]
        out[f"hybrid{sfx}"] = hyb
        for d in CE_DEPTHS:
            if s == "kind" or d == MAIN_CE:
                out[f"hybrid+ce@{d}{sfx}"] = reranked(hyb, r.ce, d)
    out["dense_exact"] = r.exact["kind"]
    out["dense_hnsw_ef40"] = r.dense_ef40
    out["hybrid_bm25_dense"] = hybrid_hits(r.bm25["kind"], r.dense["kind"], w)
    out["hybrid:no-reviews"] = hybrid_hits(r.fts["kind-no-reviews"], r.dense["kind-no-reviews"], w)
    if "kind-oracle-category" in r.fts:
        out["hybrid:oracle-category"] = hybrid_hits(
            r.fts["kind-oracle-category"], r.dense["kind-oracle-category"], w
        )
    return out


def ann_overlap(r: Routes, k: int = 10) -> dict[str, float]:
    exact = {h.chunk_id for h in r.exact["kind"][:k]}
    if not exact:
        return {}
    return {
        "ef100": len(exact & {h.chunk_id for h in r.dense["kind"][:k]}) / len(exact),
        "ef40": len(exact & {h.chunk_id for h in r.dense_ef40[:k]}) / len(exact),
    }


def summarize(
    records: Sequence[dict[str, Any]], arm: str, metric: str, params: E3Params
) -> dict[str, float]:
    values = np.array([rec["metrics"][arm][metric] for rec in records if arm in rec["metrics"]])
    if len(values) == 0:
        return {}
    return bootstrap_mean(values, n_boot=params.n_boot, seed=params.seed).as_dict() | {
        "n": len(values)
    }


def paired(
    records: Sequence[dict[str, Any]], arm: str, base: str, metric: str, params: E3Params
) -> dict[str, float]:
    rows = [rec for rec in records if arm in rec["metrics"] and base in rec["metrics"]]
    if not rows:
        return {}
    a = np.array([rec["metrics"][arm][metric] for rec in rows])
    b = np.array([rec["metrics"][base][metric] for rec in rows])
    return paired_difference(a, b, n_boot=params.n_boot, seed=params.seed).as_dict()


def percentile(values: Sequence[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    return float(ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))])


async def measure_latency(
    ctx: E3Context, queries: Sequence[LabeledQuery], weights: tuple[float, float]
) -> dict[str, Any]:
    retr = Retriever.for_postgres(
        ctx.conn, PgVectorIndex(ctx.conn, ef_search=ctx.params.ef_search), ctx.encoder, ctx.reranker
    )
    w = {"fts": weights[0], "dense": weights[1]}
    configs: dict[str, tuple[RetrievalConfig, Strategy]] = {
        "fts": (RetrievalConfig(mode="fts", depth=DEPTH, top_k=DEPTH), "kind"),
        "dense": (RetrievalConfig(mode="dense", depth=DEPTH, top_k=DEPTH), "kind"),
        "hybrid": (RetrievalConfig(mode="hybrid", depth=DEPTH, top_k=DEPTH, weights=w), "kind"),
        f"hybrid+ce@{MAIN_CE}": (
            RetrievalConfig(
                mode="hybrid",
                depth=DEPTH,
                top_k=DEPTH,
                weights=w,
                rerank=True,
                rerank_candidates=MAIN_CE,
            ),
            "kind",
        ),
        "hybrid:window": (
            RetrievalConfig(mode="hybrid", depth=DEPTH, top_k=DEPTH, weights=w),
            "window",
        ),
        f"hybrid+ce@{MAIN_CE}:window": (
            RetrievalConfig(
                mode="hybrid",
                depth=DEPTH,
                top_k=DEPTH,
                weights=w,
                rerank=True,
                rerank_candidates=MAIN_CE,
            ),
            "window",
        ),
    }
    out: dict[str, Any] = {}
    for name, (cfg, strategy) in configs.items():
        for q in queries[:10]:  # warm-up: model load, buffer cache
            await retr.retrieve(q.query, cfg, ChunkFilter(strategy))
        stages: dict[str, list[float]] = defaultdict(list)
        for q in queries:
            res = await retr.retrieve(q.query, cfg, ChunkFilter(strategy))
            for stage, ms in res.timings_ms.items():
                stages[stage].append(ms)
        out[name] = {
            stage: {
                "p50_ms": round(percentile(v, 0.5), 2),
                "p95_ms": round(percentile(v, 0.95), 2),
                "mean_ms": round(statistics.fmean(v), 2),
            }
            for stage, v in stages.items()
        }
        out[name]["n"] = len(queries)
    return out


async def latency_only(
    stored: Mapping[str, Any], *, dsn: str, timeouts: tuple[float, float]
) -> dict[str, Any]:
    """Latency pass alone, on the same test queries and chosen weights as a stored run."""
    params = E3Params(**stored["params"])
    with gzip.open(PRIVATE_DIR / "queries.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    queries = [
        LabeledQuery(
            **{k: v for k, v in r.items() if k != "exclude"},
            exclude={k: tuple(v) for k, v in r["exclude"].items()},
        )
        for r in rows
    ]
    chosen = stored["tuning"]["chosen"]
    weights = (float(chosen["fts"]), float(chosen["dense"]))
    conn = await store.connect(dsn, connect_timeout_s=timeouts[0], command_timeout_s=timeouts[1])
    try:
        ctx = E3Context(
            conn, SentenceTransformerEncoder(), CrossEncoderReranker(), {}, {}, {}, params
        )
        test = [q for q in queries if q.split == "test"][: params.latency_queries]
        return await measure_latency(ctx, test, weights)
    finally:
        await conn.close()


def write_private_queries(queries: Sequence[LabeledQuery], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    for q in queries:
        rec = asdict(q)
        rec["exclude"] = {k: list(v) for k, v in q.exclude.items()}
        buf.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    return runinfo.sha256_file(path)


async def run_e3(
    params: E3Params,
    *,
    dsn: str,
    timeouts: tuple[float, float],
    encoder: TextEncoder | None = None,
    reranker: Reranker | None = None,
    private_dir: Path = PRIVATE_DIR,
) -> dict[str, Any]:
    started = time.perf_counter()
    conn = await store.connect(dsn, connect_timeout_s=timeouts[0], command_timeout_s=timeouts[1])
    try:
        items = await store.fetch_item_docs(conn)
        exact: dict[str, InMemoryVectorIndex] = {}
        bm25: dict[str, BM25Index] = {}
        texts: dict[str, dict[str, str]] = {}
        chunks_by_item: dict[Strategy, dict[str, list[tuple[str, str]]]] = {}
        corpus: dict[str, Any] = {}
        for s in STRATEGIES:
            meta, chunk_texts, vecs = await store.load_all_chunks(conn, s)
            if not meta:
                raise RuntimeError(f"no '{s}' chunks; run `make chunks` first")
            exact[s] = InMemoryVectorIndex(meta, vecs)
            bm25[s] = BM25Index.build(meta, chunk_texts)
            texts[s] = {m.chunk_id: t for m, t in zip(meta, chunk_texts, strict=True)}
            by_item: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for m, t in zip(meta, chunk_texts, strict=True):
                by_item[m.item_id].append((m.chunk_id, t))
            chunks_by_item[s] = by_item
            corpus[s] = {"chunks": len(meta), "items": len(by_item)}
            logger.info("loaded corpus", extra={"strategy": s, "chunks": len(meta)})
        queries, label_stats = build_labels(
            items, chunks_by_item, n_items=params.n_items, seed=params.seed
        )
        queries_sha = write_private_queries(queries, private_dir / "queries.jsonl.gz")
        groups = group_members(items)
        encoder = encoder or SentenceTransformerEncoder()
        reranker = reranker or CrossEncoderReranker()
        ctx = E3Context(conn, encoder, reranker, exact, bm25, texts, params)
        qvecs = encoder.encode([q.query for q in queries])

        # Pass 1: routes for every query. Pass 2: hybrid weights chosen on dev only.
        # Pass 3: cross-encoder scores for the chosen fused order.
        routes: dict[str, Routes] = {}
        for i, q in enumerate(queries):
            routes[q.qid] = await compute_routes(ctx, q, qvecs[i])
            if i % 100 == 0:
                logger.info("routes", extra={"done": i, "of": len(queries)})
        dev = [q for q in queries if q.split == "dev"]
        tuning: dict[str, float] = {}
        for w in WEIGHT_GRID:
            vals = []
            for q in dev:
                hits = hybrid_hits(routes[q.qid].fts["kind"], routes[q.qid].dense["kind"], w)
                rank = first_rank(item_list(hits), {q.target})
                vals.append(1.0 / np.log2(rank + 1) if 0 < rank <= 10 else 0.0)
            tuning[f"{w[0]}:{w[1]}"] = float(np.mean(vals)) if vals else 0.0
        best = max(WEIGHT_GRID, key=lambda w: (tuning[f"{w[0]}:{w[1]}"], w == (1, 1)))
        for i, q in enumerate(queries):
            score_ce(ctx, q, routes[q.qid], best)
            if i % 100 == 0:
                logger.info("rerank", extra={"done": i, "of": len(queries)})

        records: list[dict[str, Any]] = []
        overlaps: list[dict[str, float]] = []
        for q in queries:
            r = routes[q.qid]
            relevant = groups.get(q.title_group, set()) | {q.target}
            metrics: dict[str, dict[str, float]] = {}
            ranks: dict[str, int] = {}
            for arm, hits in arms_for(r, best).items():
                its = item_list(hits)
                rank = first_rank(its, {q.target})
                ranks[arm] = rank
                metrics[arm] = per_query_metrics(rank, first_rank(its, relevant))
            records.append(
                {
                    "qid": q.qid,
                    "set": q.query_set,
                    "split": q.split,
                    "target": q.target,
                    "source_field": q.source_field,
                    "excluded_chunks": {k: len(v) for k, v in q.exclude.items()},
                    "group_size": len(relevant),
                    "ranks": ranks,
                    "metrics": metrics,
                }
            )
            if q.split == "test":
                overlaps.append(ann_overlap(r))

        latency_set = [q for q in queries if q.split == "test"][: params.latency_queries]
        latency = await measure_latency(ctx, latency_set, best)
    finally:
        await conn.close()

    arms = sorted({a for rec in records for a in rec["metrics"]})
    results: dict[str, Any] = {"by_set": {}, "pooled": {}}
    metric_names = [
        *(f"recall@{k}" for k in KS),
        "mrr",
        "ndcg@10",
        "lenient_recall@10",
        "lenient_mrr",
    ]
    for name in ("metadata", "heldout"):
        test = [rec for rec in records if rec["split"] == "test" and rec["set"] == name]
        results["by_set"][name] = {
            "n": len(test),
            "arms": {a: {m: summarize(test, a, m, params) for m in metric_names} for a in arms},
            "vs_hybrid": {
                a: {
                    m: paired(test, a, "hybrid", m, params) for m in ("recall@10", "mrr", "ndcg@10")
                }
                for a in arms
                if a != "hybrid"
            },
        }
    ann = {
        k: round(float(np.mean([o[k] for o in overlaps if k in o])), 4) for k in ("ef100", "ef40")
    }
    return {
        "params": asdict(params),
        "corpus": corpus,
        "labels": label_stats
        | {
            "queries": len(queries),
            "by_set_split": {
                f"{s}/{sp}": sum(1 for q in queries if q.query_set == s and q.split == sp)
                for s in ("metadata", "heldout")
                for sp in ("dev", "test")
            },
            "queries_sha256": queries_sha,
            "source_field": {
                f: sum(1 for q in queries if q.source_field == f)
                for f in ("description", "features")
            },
        },
        "tuning": {
            "metric": "dev nDCG@10 (pooled sets), hybrid fts:dense weights",
            "grid": tuning,
            "chosen": {"fts": best[0], "dense": best[1]},
        },
        "fixed": {
            "rrf_k": RRF_K,
            "depth": DEPTH,
            "main_rerank_candidates": MAIN_CE,
            "ef_search": params.ef_search,
        },
        "results": results,
        "ann_recall@10_vs_exact": ann,
        "latency": latency,
        "models": {"encoder": encoder.identity, "reranker": reranker.identity},
        "records": records,
        "seconds": round(time.perf_counter() - started, 1),
    }


# --------------------------------------------------------------------------- report


ARM_LABELS = {
    "bm25": "BM25 (in-memory reference)",
    "fts": "Postgres FTS (ts_rank)",
    "dense": "Dense (pgvector HNSW)",
    "hybrid": "Hybrid RRF (FTS + dense)",
    "hybrid+ce@50": "Hybrid + cross-encoder (top 50)",
}
MAIN_ARMS = ("bm25", "fts", "dense", "hybrid", "hybrid+ce@50")
CHUNK_ARMS = ("fts:window", "dense:window", "hybrid:window", "hybrid+ce@50:window")
ARM_LABELS["hybrid+ce@50:window"] = "Hybrid + cross-encoder (top 50), windows"
OTHER_ARMS = (
    "hybrid_bm25_dense",
    "hybrid:no-reviews",
    "hybrid:oracle-category",
    "hybrid+ce@20",
    "hybrid+ce@100",
    "dense_exact",
    "dense_hnsw_ef40",
)


def _fmt(iv: Mapping[str, float]) -> str:
    if not iv:
        return "n/a"
    return f"{iv['mean']:.3f} [{iv['ci_low']:.3f}, {iv['ci_high']:.3f}]"


def _diff(iv: Mapping[str, float]) -> str:
    if not iv:
        return "n/a"
    sig = "" if iv["ci_low"] <= 0 <= iv["ci_high"] else " *"
    return f"{iv['mean']:+.3f} [{iv['ci_low']:+.3f}, {iv['ci_high']:+.3f}]{sig}"


def _table(res: Mapping[str, Any], arms: Sequence[str]) -> list[str]:
    lines = [
        "| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |",
        "|---|---|---|---|---|---|",
    ]
    for a in arms:
        if a not in res["arms"]:
            continue
        m = res["arms"][a]
        d = res["vs_hybrid"].get(a, {}).get("ndcg@10", {})
        lines.append(
            f"| {ARM_LABELS.get(a, a)} | {_fmt(m['recall@5'])} | {_fmt(m['recall@10'])} | "
            f"{_fmt(m['mrr'])} | {_fmt(m['ndcg@10'])} | {_diff(d) if d else '—'} |"
        )
    return lines


def render_report(
    result: Mapping[str, Any], meta: Mapping[str, Any], findings: Sequence[str]
) -> str:
    by_set = result["results"]["by_set"]
    lab = result["labels"]
    lines = [
        "# E3: retrieval ablation",
        "",
        f"Commit `{meta['git_commit']}`{' (uncommitted changes)' if meta['git_dirty'] else ''}, "
        f"generated {meta['generated_at']} on {meta['machine']['summary']}. No LLM was used.",
        "",
        "## Findings",
        "",
        *findings,
        "",
        "## Method",
        "",
        f"- Corpus: `item_chunks` built by `make chunks` (ADR-0013): `kind` strategy "
        f"{result['corpus']['kind']['chunks']:,} chunks, `window` strategy "
        f"{result['corpus']['window']['chunks']:,} chunks, over "
        f"{result['corpus']['kind']['items']:,} items.",
        f"- Encoder `{result['models']['encoder']}`; reranker `{result['models']['reranker']}`.",
        f"- Labels (no LLM): {lab['sampled_items']} sampled items (seed "
        f"{result['params']['seed']}) "
        f"out of {lab['items_with_unique_sentence']:,} items that have a sentence (8-25 words, "
        "from "
        "the description or a feature bullet) found in no other item. Two query sets per item:",
        "  - **metadata**: the sentence as is.",
        "  - **heldout**: title words removed from the sentence, and every chunk of the target "
        "item sharing a word 5-gram with it excluded from the candidates, so the item must be "
        f"found through its other chunks ({lab['heldout_dropped']} items dropped: too few words "
        "left "
        "or no other chunk).",
        f"- Split by item hash: {json.dumps(lab['by_set_split'])}. Only the hybrid RRF weights are "
        f"tuned on dev (grid {json.dumps(result['tuning']['grid'])}; chosen "
        f"{json.dumps(result['tuning']['chosen'])}); RRF k = {result['fixed']['rrf_k']:.0f}, "
        f"route depth {result['fixed']['depth']}, reranker depth "
        f"{result['fixed']['main_rerank_candidates']} "
        "and `hnsw.ef_search` "
        f"{result['fixed']['ef_search']} were fixed in advance. All numbers below are on **test**.",
        "- Item-level metrics: the chunk list is deduplicated to items in order; strict relevance "
        "is the source item only. 95% bootstrap CIs over queries; Δ columns are paired differences "
        "against hybrid RRF (`*` = CI excludes 0).",
        "",
    ]
    for name in ("metadata", "heldout"):
        res = by_set[name]
        lines += [
            f"## Results: {name} set (n = {res['n']})",
            "",
            "Main arms (`kind` chunking):",
            "",
            *_table(res, MAIN_ARMS),
            "",
            "Chunking strategy (`window`: 120-word windows, stride 90):",
            "",
            *_table(res, CHUNK_ARMS),
            "",
            "Other ablations (`kind` chunking): true BM25 fused with dense, no review chunks, an "
            "oracle category filter (the target's level-2 category, FR-K2 filters), reranker "
            "depth, "
            "exact vs HNSW dense:",
            "",
            *_table(res, OTHER_ARMS),
            "",
        ]
        rk = res["arms"]
        lines += [
            "Top-k (hybrid + cross-encoder top 50): Recall@1 "
            f"{_fmt(rk['hybrid+ce@50']['recall@1'])}, @5 {_fmt(rk['hybrid+ce@50']['recall@5'])}, "
            f"@10 {_fmt(rk['hybrid+ce@50']['recall@10'])}, @20 "
            f"{_fmt(rk['hybrid+ce@50']['recall@20'])}.",
            "Lenient (any edition in the title group counts), hybrid + CE: Recall@10 "
            f"{_fmt(rk['hybrid+ce@50']['lenient_recall@10'])}, MRR "
            f"{_fmt(rk['hybrid+ce@50']['lenient_mrr'])}.",
            "",
        ]
    ann = result["ann_recall@10_vs_exact"]
    lines += [
        "## HNSW vs exact search",
        "",
        f"Overlap of the top-10 chunks with exact cosine search (test queries, `kind`): "
        f"ef_search 100: {ann['ef100']:.3f}, ef_search 40: {ann['ef40']:.3f}.",
        "",
        "## Latency per stage",
        "",
        f"Sequential, warm, on {meta['machine']['summary']}; Postgres in Docker (Colima) on the "
        "same "
        "machine; CPU only. Milliseconds, p50 / p95.",
        "",
        "| Pipeline | embed | fts | ann | fuse | rerank | total |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, stages in result["latency"].items():
        cells = []
        for st in ("embed", "fts", "ann", "fuse", "rerank", "total"):
            v = stages.get(st)
            cells.append(f"{v['p50_ms']:.1f} / {v['p95_ms']:.1f}" if v else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limitations",
        "",
        "- **Bias 1, verbatim text.** In the metadata set the query is a sentence that sits "
        "verbatim "
        "in the index, which favors lexical retrieval. The heldout set removes the source chunks "
        "and "
        "title words, but its query is still catalog prose, not a shopper's question.",
        "- **Bias 2, one target per query.** Other items can answer a query just as well; strict "
        "metrics count them as misses. The lenient columns only recover other editions of the same "
        "title. P3b re-runs these metrics on the human-checked FR-K5 questions.",
        "- **No reviews in the queries.** The labels come from item metadata, so they cannot show "
        "whether review chunks help questions about experience (durability, complaints). The "
        "no-reviews ablation therefore measures only what reviews cost or add for metadata "
        "queries.",
        "- Postgres FTS uses `ts_rank` (no IDF) with English stemming; the BM25 arm has IDF but no "
        "stemming. HNSW graphs are built with random levels, so dense numbers can shift slightly "
        "after a rebuild; exact search is reported for that reason.",
        "- Latency is single-user, warm cache, one machine; it is not a throughput benchmark.",
        "- One run (deterministic given the built index); CIs reflect query sampling only.",
        "",
        "## What was tried and did not work",
        "",
        *meta["did_not_work"],
        "",
        "## Reproduce",
        "",
        "```bash",
        "make up && make data && make chunks   # once",
        "make eval-e3",
        "```",
        "",
        f"Query file (private, contains catalog text): `data/private/e3/queries.jsonl.gz`, SHA-256 "
        f"`{lab['queries_sha256']}`. Per-query ranks (IDs only) are in `results.json`.",
        "",
    ]
    return "\n".join(lines)


def _did_not_work() -> list[str]:
    if DID_NOT_WORK_PATH.exists():
        return DID_NOT_WORK_PATH.read_text(encoding="utf-8").strip().splitlines()
    return ["- (none recorded)"]


FINDINGS_PATH = Path("docs/results/e3/findings.md")


def _findings() -> list[str]:
    if FINDINGS_PATH.exists():
        return FINDINGS_PATH.read_text(encoding="utf-8").strip().splitlines()
    return ["- (see the tables; findings are written after the run)"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-root", type=Path, default=Path("docs/results/e3"))
    parser.add_argument("--n-items", type=int, default=E3Params().n_items)
    parser.add_argument("--latency-queries", type=int, default=E3Params().latency_queries)
    parser.add_argument("--render-only", type=Path, default=None)
    parser.add_argument(
        "--latency-only",
        type=Path,
        default=None,
        help="re-measure the latency pass for an existing results directory and re-render",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, "console")
    if args.render_only is not None:
        stored = json.loads((args.render_only / "results.json").read_text(encoding="utf-8"))
        stored_meta = stored.pop("meta")
        stored_meta["did_not_work"] = _did_not_work()
        (args.render_only / "report.md").write_text(
            render_report(stored, stored_meta, _findings()), encoding="utf-8"
        )
        print(f"E3 report re-rendered in {args.render_only}")
        return
    if args.latency_only is not None:
        stored = json.loads((args.latency_only / "results.json").read_text(encoding="utf-8"))
        stored["latency"] = asyncio.run(
            latency_only(
                stored,
                dsn=settings.postgres_dsn_asyncpg,
                timeouts=(settings.db_connect_timeout_s, settings.db_statement_timeout_s),
            )
        )
        stored["meta"]["latency_remeasured_at"] = runinfo.utc_now()
        (args.latency_only / "results.json").write_text(
            json.dumps(stored, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        stored_meta = stored.pop("meta")
        stored_meta["did_not_work"] = _did_not_work()
        (args.latency_only / "report.md").write_text(
            render_report(stored, stored_meta, _findings()), encoding="utf-8"
        )
        print(f"E3 latency re-measured in {args.latency_only}")
        return
    params = E3Params(n_items=args.n_items, latency_queries=args.latency_queries)
    result = asyncio.run(
        run_e3(
            params,
            dsn=settings.postgres_dsn_asyncpg,
            timeouts=(settings.db_connect_timeout_s, settings.db_statement_timeout_s),
        )
    )
    commit, dirty = runinfo.commit_and_dirty()
    stats_path = Path("docs/results/p3-chunk-stats.json")
    meta: dict[str, Any] = {
        "experiment": "E3",
        "git_commit": commit,
        "git_dirty": dirty,
        "generated_at": runinfo.utc_now(),
        "uv_lock_sha256": runinfo.sha256_file(Path("uv.lock"))
        if Path("uv.lock").exists()
        else None,
        "chunk_stats_sha256": runinfo.sha256_file(stats_path) if stats_path.exists() else None,
        "llm_used": False,
        "runs": 1,
        "machine": runinfo.machine(),
        "did_not_work": _did_not_work(),
    }
    out_dir = args.out_root / (commit + ("-dirty" if dirty else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, **result}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_report(result, meta, _findings()), encoding="utf-8")
    print(f"E3 written to {out_dir} in {result['seconds']}s")


__all__ = ["E3Params", "main", "run_e3"]

if __name__ == "__main__":
    main()
