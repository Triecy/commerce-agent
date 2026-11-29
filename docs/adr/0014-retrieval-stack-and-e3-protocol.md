# ADR-0014: Retrieval stack, reranker and the E3 protocol

- Status: Accepted for the stack and the E3 protocol; **the retrieval default (decision 3) is
  provisional** until P3b re-runs the retrieval metrics on the human-checked FR-K5 questions
- Date: 2026-11-27 (revised 2026-11-28 after the owner's P3a review and the owner's choice of
  option A for the lexical route; SPEC v0.7.7)
- Spec reference: SPEC.md §6.3 (FR-K1–FR-K3, FR-K5), §8.1 (E3), ADR-0003, ADR-0013

## Context

FR-K2 asks for hybrid retrieval (Postgres full-text + vectors, RRF, SQL filters) and FR-K3 for
a local cross-encoder stage evaluated as an E3 arm. E3 has to choose and explain a default
without paid calls, which means labels built from item metadata, with known biases.

## Decision

1. **Stack.** `Retriever` runs a lexical route and pgvector HNSW (cosine, one partial index per chunking
   strategy, `ef_search` 100, `hnsw.iterative_scan = relaxed_order` so SQL filters do not starve
   the result) behind the `VectorIndex` interface; weighted RRF (`k = 60`); optional cross-encoder
   rerank of the top candidates, with the rest kept below them in fused order. Category and price
   filters are SQL predicates on columns copied into `item_chunks`. Every stage is timed.
   **Lexical route (owner decision 2026-11-28, option A):**
   - Primary: **in-process Okapi BM25** over the strategy's chunk set (`rag/bm25.py`, `k1` 1.2,
     `b` 0.75, `[a-z0-9]+` tokens, short stopword list, no stemming). Filters are applied in
     process with the same semantics as the SQL predicates (tested against the reference).
   - **Freshness:** each in-memory snapshot records a checksum of the chunk set
     (`store.chunk_set_checksum`: count + MD5 over chunk ID, item, kind, price, category path
     and text, ordered by chunk ID), read in the same repeatable-read transaction as the texts.
     `BM25Lexical.refresh` compares it with the database and rebuilds when it differs; a stale
     snapshot is dropped before the rebuild, so it never serves chunk IDs that may be gone.
     The check runs at startup and on refresh (P4 wires it to a timer and to `make chunks`),
     not per request. E3 (`02e08ec68b0e`) measured 3.1 s for the check, because it hashes every
     chunk; P4 keeps it off the request path and may replace it with a cheaper version marker.
   - **Fallback:** Postgres FTS (`to_tsquery` over OR-ed `[a-z0-9]+` tokens, `ts_rank` with
     length normalization). Used when the BM25 snapshot is missing, stale or raises; the result
     carries `degraded: ["lexical_fts_fallback"]` (SPEC §7.2, Flow Q level Q1). A failure of
     FTS itself is not swallowed.
   - Cost: about 370 MB per process for the window index (scratch measurement) and 24.5 s to
     load 369,834 windows from Postgres and build at startup (E3); each process holds its own
     copy.
2. **Reranker.** `cross-encoder/ms-marco-MiniLM-L6-v2`, revision
   `233902d25c440f23af6f7d6e94d2946bac0bee0a`, license Apache-2.0 (verified via the Hugging Face
   API on 2026-11-26), CPU, `max_length` 512. It was trained on MS MARCO, whose terms allow
   non-commercial research use only; this project is non-commercial (ADR-0002), so it is
   acceptable here and must be revisited before any commercial use. (`BAAI/bge-reranker-base`,
   MIT, about 12 times larger, was the alternative; not needed given the measured gain.)
3. **Default for P3b answer generation (provisional):** `window` chunks + **BM25 +
   cross-encoder on the top 20**; contender: BM25 + dense RRF (weights tuned on dev) +
   cross-encoder on the top 20. P3b chooses between them on the human-checked FR-K5 questions
   with paired CIs (both fit the 500 ms budget of SPEC §7.3, which stays). History of this
   decision (`docs/results/e3/`):
   - P3a default: windows + hybrid RRF (Postgres FTS 1, dense 0.5) + cross-encoder top 50.
   - Owner review: with that pipeline, reranking 20 instead of 50 windows is a significant loss
     on both label sets. FTS + cross-encoder ties it, and BM25 + cross-encoder (top 50) beats it
     significantly on both sets; at top 20 BM25 + cross-encoder still beats it on heldout and
     ties it on metadata. Hybrid + cross-encoder is therefore *not* shown to be better than
     lexical + cross-encoder on these labels.
   - Nothing on the Postgres FTS path fits 500 ms (FTS alone is about 0.6 s p50). The owner
     chose option A: BM25 in process (3 ms) as the lexical route, FTS as the fallback, rerank
     top 20.
   - Measured on committed code (E3 `02e08ec68b0e`, owner condition 4): the default takes 0.20 s
     p50 / 0.26 s p95 end to end; the contender (RRF weights BM25 1, dense 0.5, tuned on dev)
     0.22 s / 0.28 s. The contender **ties** the default: nDCG@10 -0.004 [-0.011, +0.000]
     (metadata) and +0.003 [-0.004, +0.011] (heldout), paired. Against the P3a default the new
     default gains +0.007 [-0.004, +0.022] (metadata) and +0.018 [+0.005, +0.031] (heldout) at
     about one sixth of the latency. Without the cross-encoder, fusing dense into BM25 lowers
     metadata nDCG@10 from 0.933 to 0.757.
   - Dense stays as the contender because both label sets favor lexical matching (verbatim
     catalog sentences) and dense is the only route that can match a paraphrased question.
   - The bge query instruction does not help the full pipeline; not adopted.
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

- The P3a default took 1.22 s p50 / 1.86 s p95 end to end on the owner's CPU (FTS 0.68 s,
  rerank 0.51 s; E3 `02e08ec68b0e`), over the 500 ms Flow Q retrieval budget of SPEC §7.3. The option-A default
  fits it; the degraded FTS fallback does not, so a Q1 response will usually also skip the
  rerank (Q2, deadline-driven, built in P4).
- The lexical route now lives in the application process: memory and startup time grow with
  the chunk set, every process builds its own index, and freshness depends on the checksum
  check being run. In return the most expensive and weakest stage is gone. A BM25 Postgres
  extension (ParadeDB `pg_search`, VectorChord-bm25) would keep it in the database; not chosen,
  because it adds an extension dependency to the Compose stack for a single-machine project.
- FR-K2 changed accordingly (SPEC v0.7.7): "lexical route" instead of "Postgres FTS".
- Windows lose per-review metadata (rating, helpful votes) that `kind` chunks keep, and need 1.9
  times the storage and FTS work. `kind` chunks stay in the table for E4 analysis and for a
  possible "windows inside field boundaries" variant (split long fields only), which would keep
  per-review metadata; it is a P3b/P4 candidate, not built.
- The default rests on metadata-derived labels with two stated biases (verbatim text; one target
  per query). P3b re-runs the same retrieval metrics on the human-checked FR-K5 questions at no
  LLM cost; if the ranking of arms changes, this ADR is revised.
- E3 is deterministic except for filtered HNSW search with iterative scan (the oracle-category
  ablation): 6-17 of 982 queries change rank between runs (nDCG@10 0.784-0.785). Every other arm,
  including the default and the contender, reproduced its per-query ranks exactly across the
  last four runs; latency varies by a few percent.
- First E3 run: the cross-encoder returned NaN for most chunks (misaligned memory-mapped weights
  + Accelerate float32 GEMM on macOS 13 / torch 2.11) and NaN sort keys silently kept the fused
  order. The run was discarded and repeated after the fix; details in
  `docs/results/e3/did-not-work.md`.
