# ADR-0014: Retrieval stack, reranker and the E3 protocol

- Status: Accepted (default to be re-checked on the human-checked FR-K5 questions in P3b)
- Date: 2026-11-27
- Spec reference: SPEC.md §6.3 (FR-K1–FR-K3, FR-K5), §8.1 (E3), ADR-0003, ADR-0013

## Context

FR-K2 asks for hybrid retrieval (Postgres full-text + vectors, RRF, SQL filters) and FR-K3 for
a local cross-encoder stage evaluated as an E3 arm. E3 has to choose and explain a default
without paid calls, which means labels built from item metadata, with known biases.

## Decision

1. **Stack.** `Retriever` runs Postgres FTS (`to_tsquery` over OR-ed `[a-z0-9]+` tokens,
   `ts_rank` with length normalization) and pgvector HNSW (cosine, one partial index per chunking
   strategy, `ef_search` 100, `hnsw.iterative_scan = relaxed_order` so SQL filters do not starve
   the result) behind the `VectorIndex` interface; weighted RRF (`k = 60`); optional cross-encoder
   rerank of the top candidates, with the rest kept below them in fused order. Category and price
   filters are SQL predicates on columns copied into `item_chunks`. Every stage is timed.
2. **Reranker.** `cross-encoder/ms-marco-MiniLM-L6-v2`, revision
   `233902d25c440f23af6f7d6e94d2946bac0bee0a`, license Apache-2.0 (verified via the Hugging Face
   API on 2026-11-26), CPU, `max_length` 512. It was trained on MS MARCO, whose terms allow
   non-commercial research use only; this project is non-commercial (ADR-0002), so it is
   acceptable here and must be revisited before any commercial use. (`BAAI/bge-reranker-base`,
   MIT, about 12 times larger, was the alternative; not needed given the measured gain.)
3. **Default for P3b answer generation:** `window` chunks + hybrid RRF (fts 1, dense 0.5, tuned
   on dev) + cross-encoder on the top 50. Measured result (`docs/results/e3/`): best arm on both
   label sets, with significant paired gains over the same pipeline on `kind` chunks.
4. **All retrieved text is untrusted data.** Windows mix seller text and review text, so FR-K8
   delimits and labels **every** retrieved chunk as data, not only review chunks. Citations point
   to chunk IDs (120-word windows are specific enough to verify, FR-K6).
5. **E3 protocol.** Labels from item metadata (a unique 8-25-word sentence per sampled item, a
   `metadata` set and a `heldout` set with source chunks excluded and title words removed);
   25% dev / 75% test by item hash; only RRF weights tuned on dev; routes computed once and every
   arm derived from them (exact); item-level metrics with bootstrap CIs and paired differences.
   Query text stays in `data/private/e3/`; per-query ranks are committed.
6. **Safety net found by E3:** every loaded model's weights are copied into aligned memory, and
   the reranker raises on any non-finite score (see "Consequences").

## Consequences

- The default takes 1.11 s p50 / 1.70 s p95 end to end on the owner's CPU (FTS 0.58 s, rerank
  0.50 s; the same pipeline on `kind` chunks takes 1.77 s, because long fields make the
  cross-encoder slower). That is fine for E4 (offline) but tight for an interactive Flow Q budget; P4 must either rerank fewer candidates (20 was statistically
  indistinguishable from 50 here), cap rerank time with a deadline and degrade to fused order
  (SPEC §7.2), or both.
- Windows lose per-review metadata (rating, helpful votes) that `kind` chunks keep, and need 1.9
  times the storage and FTS work. `kind` chunks stay in the table for E4 analysis and for a
  possible "windows inside field boundaries" variant (split long fields only), which would keep
  per-review metadata; it is a P3b/P4 candidate, not built.
- The default rests on metadata-derived labels with two stated biases (verbatim text; one target
  per query). P3b re-runs the same retrieval metrics on the human-checked FR-K5 questions at no
  LLM cost; if the ranking of arms changes, this ADR is revised.
- First E3 run: the cross-encoder returned NaN for most chunks (misaligned memory-mapped weights
  + Accelerate float32 GEMM on macOS 13 / torch 2.11) and NaN sort keys silently kept the fused
  order. The run was discarded and repeated after the fix; details in
  `docs/results/e3/did-not-work.md`.
