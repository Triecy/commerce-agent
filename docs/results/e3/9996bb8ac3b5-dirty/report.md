# E3: retrieval ablation

Commit `9996bb8ac3b5` (uncommitted changes), generated 2026-11-27T12:19:31Z on Apple M2, 8 cores, 16 GiB RAM, macOS-13.5-arm64-arm-64bit. No LLM was used.

## Findings

- **Best arm on both label sets: windows + hybrid RRF + cross-encoder (top 50).** nDCG@10 0.949
  [0.930, 0.968] on the metadata set and 0.074 [0.050, 0.100] on the heldout set. The paired
  gain over the same pipeline on `kind` chunks is +0.061 [+0.036, +0.088] (metadata) and
  +0.026 [+0.005, +0.048] (heldout). It is also faster than reranking `kind` chunks: 1.11 s p50
  end to end (rerank 0.50 s) vs 1.77 s (rerank 1.31 s), because 120-word windows are shorter than
  long descriptions and reviews, which run to the 512-token limit. It is the retrieval default for
  P3b (ADR-0014).
- **The cross-encoder is the stage that helps most.** On `kind` chunks it lifts hybrid RRF from
  0.754 to 0.888 nDCG@10 on the metadata set (+0.135 [+0.103, +0.165]) and from 0.036 to 0.048
  on the heldout set (+0.012 [+0.002, +0.023]). Reranking 20 or 100 candidates instead of 50
  changes nDCG@10 by at most +0.009 (100 on heldout); 20 vs 50 is not distinguishable. Cost on
  this laptop CPU: 1.31 s p50 for 50 `kind` chunks, 0.50 s for 50 windows.
- **Hybrid RRF alone does not beat lexical search here.** On the metadata set, fusing the much
  weaker dense route lowers nDCG@10 from 0.900 (FTS) to 0.754; on the heldout set hybrid and its
  routes are statistically tied. The dev-tuned weights already halve the dense weight (fts 1,
  dense 0.5). This is expected under bias 1 (verbatim sentences), and is why P3b re-runs the
  metrics on human-checked questions.
- **Dense retrieval is weak on these labels** (metadata nDCG@10 0.402; exact search 0.426), and
  HNSW returns 90% of the exact top-10 at `ef_search` 100. `ef_search` 40 is no worse, because the
  `LIMIT 100` iterative scan keeps searching past `ef_search` anyway.
- **True BM25 beats Postgres `ts_rank`** where wording does not match exactly (heldout nDCG@10
  0.059 vs 0.024; metadata 0.922 vs 0.900): `ts_rank` has no IDF. Fusing BM25 instead of FTS with
  dense gives +0.022 [+0.006, +0.040] on heldout.
- **Reviews matter when the item's own wording is removed.** Dropping review chunks lowers
  heldout nDCG@10 from 0.036 to 0.017 (-0.018 [-0.034, -0.004]); on the metadata set it makes no
  difference (-0.004 [-0.022, +0.015]).
- **SQL category filters help** when the right category is known (oracle filter): +0.030
  metadata, +0.028 heldout.
- **The heldout task is very hard** for every arm (best Recall@10 0.111): with the source
  sentence's chunks removed and title words stripped, a generic product sentence rarely
  identifies one item among 25,612. Absolute heldout numbers say little; the ordering of arms is
  what is informative.
- **Latency is dominated by Postgres FTS and the cross-encoder**: hybrid p50 409 ms of which FTS
  387 ms (sorting every OR match by `ts_rank`); dense alone 18 ms. Windows make FTS slower (583-609
  ms p50) because there are 1.9 times as many chunks.

## Method

- Corpus: `item_chunks` built by `make chunks` (ADR-0013): `kind` strategy 196,878 chunks, `window` strategy 369,834 chunks, over 25,612 items.
- Encoder `BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a:seq256`; reranker `cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a:len512`.
- Labels (no LLM): 500 sampled items (seed 20261126) out of 20,684 items that have a sentence (8-25 words, from the description or a feature bullet) found in no other item. Two query sets per item:
  - **metadata**: the sentence as is.
  - **heldout**: title words removed from the sentence, and every chunk of the target item sharing a word 5-gram with it excluded from the candidates, so the item must be found through its other chunks (18 items dropped: too few words left or no other chunk).
- Split by item hash: {"heldout/dev": 131, "heldout/test": 351, "metadata/dev": 135, "metadata/test": 365}. Only the hybrid RRF weights are tuned on dev (grid {"0.5:1": 0.24653049825724152, "1:0.5": 0.4020843406648138, "1:1": 0.35729504096094805, "1:2": 0.24653049825724152, "2:1": 0.4020843406648138}; chosen {"dense": 0.5, "fts": 1}); RRF k = 60, route depth 100, reranker depth 50 and `hnsw.ef_search` 100 were fixed in advance. All numbers below are on **test**.
- Item-level metrics: the chunk list is deduplicated to items in order; strict relevance is the source item only. 95% bootstrap CIs over queries; Δ columns are paired differences against hybrid RRF (`*` = CI excludes 0).

## Results: metadata set (n = 365)

Main arms (`kind` chunking):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| BM25 (in-memory reference) | 0.967 [0.948, 0.984] | 0.981 [0.967, 0.995] | 0.903 [0.877, 0.927] | 0.922 [0.901, 0.942] | +0.169 [+0.138, +0.198] * |
| Postgres FTS (ts_rank) | 0.948 [0.926, 0.967] | 0.959 [0.940, 0.978] | 0.881 [0.854, 0.907] | 0.900 [0.876, 0.923] | +0.146 [+0.120, +0.172] * |
| Dense (pgvector HNSW) | 0.449 [0.403, 0.501] | 0.490 [0.441, 0.542] | 0.380 [0.338, 0.423] | 0.402 [0.358, 0.448] | -0.352 [-0.387, -0.315] * |
| Hybrid RRF (FTS + dense) | 0.852 [0.816, 0.885] | 0.934 [0.907, 0.959] | 0.699 [0.662, 0.736] | 0.754 [0.721, 0.785] | — |
| Hybrid + cross-encoder (top 50) | 0.926 [0.899, 0.951] | 0.937 [0.910, 0.959] | 0.874 [0.843, 0.902] | 0.888 [0.859, 0.913] | +0.135 [+0.103, +0.165] * |

Chunking strategy (`window`: 120-word windows, stride 90):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| fts:window | 0.953 [0.932, 0.973] | 0.967 [0.948, 0.984] | 0.909 [0.881, 0.933] | 0.923 [0.899, 0.944] | +0.169 [+0.139, +0.199] * |
| dense:window | 0.378 [0.329, 0.427] | 0.411 [0.359, 0.460] | 0.325 [0.284, 0.370] | 0.342 [0.298, 0.387] | -0.412 [-0.457, -0.368] * |
| hybrid:window | 0.852 [0.814, 0.885] | 0.945 [0.921, 0.967] | 0.661 [0.624, 0.701] | 0.728 [0.696, 0.761] | -0.026 [-0.057, +0.005] |
| Hybrid + cross-encoder (top 50), windows | 0.978 [0.962, 0.992] | 0.978 [0.962, 0.992] | 0.940 [0.918, 0.961] | 0.949 [0.930, 0.968] | +0.196 [+0.164, +0.227] * |

Other ablations (`kind` chunking): true BM25 fused with dense, no review chunks, an oracle category filter (the target's level-2 category, FR-K2 filters), reranker depth, exact vs HNSW dense:

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| hybrid_bm25_dense | 0.871 [0.838, 0.904] | 0.948 [0.926, 0.970] | 0.703 [0.666, 0.741] | 0.760 [0.729, 0.792] | +0.006 [-0.014, +0.029] |
| hybrid:no-reviews | 0.847 [0.811, 0.879] | 0.923 [0.896, 0.948] | 0.698 [0.661, 0.735] | 0.749 [0.715, 0.781] | -0.004 [-0.022, +0.015] |
| hybrid:oracle-category | 0.876 [0.843, 0.909] | 0.959 [0.936, 0.975] | 0.734 [0.696, 0.773] | 0.786 [0.753, 0.818] | +0.030 [+0.013, +0.048] * |
| hybrid+ce@20 | 0.918 [0.888, 0.942] | 0.937 [0.912, 0.959] | 0.868 [0.837, 0.894] | 0.883 [0.854, 0.907] | +0.129 [+0.099, +0.158] * |
| hybrid+ce@100 | 0.937 [0.910, 0.959] | 0.945 [0.920, 0.967] | 0.877 [0.846, 0.904] | 0.893 [0.865, 0.918] | +0.139 [+0.107, +0.170] * |
| dense_exact | 0.477 [0.427, 0.529] | 0.526 [0.477, 0.578] | 0.402 [0.360, 0.445] | 0.426 [0.385, 0.471] | -0.328 [-0.363, -0.290] * |
| dense_hnsw_ef40 | 0.455 [0.408, 0.507] | 0.493 [0.444, 0.545] | 0.383 [0.341, 0.427] | 0.405 [0.362, 0.450] | -0.349 [-0.384, -0.312] * |

Top-k (hybrid + cross-encoder top 50): Recall@1 0.833 [0.795, 0.868], @5 0.926 [0.899, 0.951], @10 0.937 [0.910, 0.959], @20 0.951 [0.926, 0.970].
Lenient (any edition in the title group counts), hybrid + CE: Recall@10 0.940 [0.915, 0.962], MRR 0.879 [0.848, 0.908].

## Results: heldout set (n = 351)

Main arms (`kind` chunking):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| BM25 (in-memory reference) | 0.074 [0.048, 0.105] | 0.100 [0.071, 0.134] | 0.049 [0.033, 0.069] | 0.059 [0.040, 0.081] | +0.023 [+0.006, +0.041] * |
| Postgres FTS (ts_rank) | 0.034 [0.017, 0.054] | 0.043 [0.023, 0.066] | 0.021 [0.011, 0.034] | 0.024 [0.012, 0.039] | -0.011 [-0.025, +0.001] |
| Dense (pgvector HNSW) | 0.046 [0.026, 0.068] | 0.066 [0.040, 0.091] | 0.027 [0.016, 0.041] | 0.034 [0.020, 0.049] | -0.002 [-0.018, +0.014] |
| Hybrid RRF (FTS + dense) | 0.046 [0.026, 0.068] | 0.060 [0.037, 0.085] | 0.031 [0.017, 0.047] | 0.036 [0.020, 0.053] | — |
| Hybrid + cross-encoder (top 50) | 0.057 [0.034, 0.083] | 0.071 [0.046, 0.100] | 0.043 [0.026, 0.061] | 0.048 [0.029, 0.068] | +0.012 [+0.002, +0.023] * |

Chunking strategy (`window`: 120-word windows, stride 90):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| fts:window | 0.060 [0.037, 0.088] | 0.077 [0.051, 0.108] | 0.036 [0.022, 0.053] | 0.044 [0.027, 0.063] | +0.008 [-0.009, +0.027] |
| dense:window | 0.046 [0.026, 0.068] | 0.066 [0.040, 0.091] | 0.035 [0.021, 0.050] | 0.039 [0.024, 0.056] | +0.003 [-0.017, +0.022] |
| hybrid:window | 0.063 [0.040, 0.091] | 0.074 [0.051, 0.103] | 0.043 [0.027, 0.062] | 0.046 [0.030, 0.067] | +0.011 [-0.007, +0.030] |
| Hybrid + cross-encoder (top 50), windows | 0.091 [0.063, 0.123] | 0.111 [0.080, 0.148] | 0.065 [0.043, 0.089] | 0.074 [0.050, 0.100] | +0.038 [+0.019, +0.061] * |

Other ablations (`kind` chunking): true BM25 fused with dense, no review chunks, an oracle category filter (the target's level-2 category, FR-K2 filters), reranker depth, exact vs HNSW dense:

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| hybrid_bm25_dense | 0.083 [0.054, 0.114] | 0.097 [0.068, 0.131] | 0.050 [0.033, 0.071] | 0.058 [0.039, 0.080] | +0.022 [+0.006, +0.040] * |
| hybrid:no-reviews | 0.020 [0.006, 0.037] | 0.028 [0.011, 0.048] | 0.016 [0.007, 0.028] | 0.017 [0.007, 0.031] | -0.018 [-0.034, -0.004] * |
| hybrid:oracle-category | 0.083 [0.052, 0.115] | 0.109 [0.078, 0.141] | 0.055 [0.036, 0.075] | 0.064 [0.042, 0.086] | +0.028 [+0.015, +0.041] * |
| hybrid+ce@20 | 0.057 [0.034, 0.083] | 0.068 [0.043, 0.097] | 0.039 [0.024, 0.057] | 0.045 [0.028, 0.064] | +0.009 [+0.002, +0.017] * |
| hybrid+ce@100 | 0.068 [0.043, 0.097] | 0.091 [0.063, 0.123] | 0.050 [0.032, 0.071] | 0.057 [0.038, 0.079] | +0.021 [+0.009, +0.035] * |
| dense_exact | 0.048 [0.028, 0.071] | 0.068 [0.043, 0.097] | 0.031 [0.018, 0.046] | 0.037 [0.022, 0.054] | +0.001 [-0.016, +0.019] |
| dense_hnsw_ef40 | 0.043 [0.023, 0.063] | 0.063 [0.037, 0.088] | 0.027 [0.015, 0.041] | 0.033 [0.020, 0.049] | -0.003 [-0.019, +0.014] |

Top-k (hybrid + cross-encoder top 50): Recall@1 0.028 [0.014, 0.048], @5 0.057 [0.034, 0.083], @10 0.071 [0.046, 0.100], @20 0.083 [0.054, 0.114].
Lenient (any edition in the title group counts), hybrid + CE: Recall@10 0.103 [0.074, 0.134], MRR 0.072 [0.050, 0.096].

## HNSW vs exact search

Overlap of the top-10 chunks with exact cosine search (test queries, `kind`): ef_search 100: 0.899, ef_search 40: 0.912.

## Latency per stage

Sequential, warm, on Apple M2, 8 cores, 16 GiB RAM, macOS-13.5-arm64-arm-64bit; Postgres in Docker (Colima) on the same machine; CPU only. Milliseconds, p50 / p95.

| Pipeline | embed | fts | ann | fuse | rerank | total |
|---|---|---|---|---|---|---|
| dense | 11.7 / 13.0 | — | 6.2 / 9.8 | — | — | 18.1 / 21.6 |
| fts | — | 384.4 / 658.8 | — | — | — | 384.4 / 658.8 |
| hybrid | 12.6 / 13.9 | 386.7 / 660.0 | 9.5 / 11.6 | 0.1 / 0.2 | — | 408.7 / 679.6 |
| hybrid+ce@50 | 17.1 / 19.3 | 427.2 / 732.5 | 10.0 / 12.4 | 0.2 / 0.2 | 1307.0 / 1700.2 | 1769.7 / 2354.3 |
| hybrid+ce@50:window | 15.6 / 17.7 | 583.2 / 1123.0 | 10.1 / 12.2 | 0.1 / 0.1 | 502.9 / 641.6 | 1112.8 / 1704.9 |
| hybrid:window | 16.0 / 18.7 | 608.7 / 1136.6 | 10.8 / 15.1 | 0.1 / 0.2 | — | 634.1 / 1169.6 |

## Limitations

- **Bias 1, verbatim text.** In the metadata set the query is a sentence that sits verbatim in the index, which favors lexical retrieval. The heldout set removes the source chunks and title words, but its query is still catalog prose, not a shopper's question.
- **Bias 2, one target per query.** Other items can answer a query just as well; strict metrics count them as misses. The lenient columns only recover other editions of the same title. P3b re-runs these metrics on the human-checked FR-K5 questions.
- **No reviews in the queries.** The labels come from item metadata, so they cannot show whether review chunks help questions about experience (durability, complaints). The no-reviews ablation therefore measures only what reviews cost or add for metadata queries.
- Postgres FTS uses `ts_rank` (no IDF) with English stemming; the BM25 arm has IDF but no stemming. HNSW graphs are built with random levels, so dense numbers can shift slightly after a rebuild; exact search is reported for that reason.
- Latency is single-user, warm cache, one machine; it is not a throughput benchmark.
- One run (deterministic given the built index); CIs reflect query sampling only.

## What was tried and did not work

- **First E3 run, cross-encoder arms invalid (discarded).** The reranker returned NaN for every
  chunk longer than about 20 tokens, so only short title chunks were actually reranked (NaN sort
  keys silently kept the fused order; window reranking changed the target rank in 3 of 716
  queries). Cause: the cross-encoder checkpoint is memory-mapped at addresses that are not even
  4-byte aligned, and float32 GEMM in torch 2.11 on macOS 13 (Accelerate BLAS) returned `inf` on
  those buffers once a batch had about 21 rows. Fix: every loaded model's parameters are copied
  into aligned memory (`realign_parameters`), and the reranker now raises on any non-finite score.
  The bge-small encoder was checked: all its weights were aligned and re-encoding reproduced the
  stored vectors (cosine ≥ 0.9999999), so the corpus and the non-reranked arms were unaffected.
  The whole experiment was re-run.
- **Per-row HNSW maintenance for a 370k-row load** exceeded a 10-minute statement timeout; large
  loads now rebuild the index once (ADR-0013). A parallel rebuild then failed on Docker's 64 MB
  `/dev/shm`; the rebuild is serial.
- **Held-out query construction, first version:** removing title words missed plurals ("Kart" vs
  "karts"), leaking the title into the query; caught by a unit test and fixed before any run.

## Reproduce

```bash
make up && make data && make chunks   # once
make eval-e3
```

Query file (private, contains catalog text): `data/private/e3/queries.jsonl.gz`, SHA-256 `3d0d0f3325e323ff67433e1a63289ad01bd87422fe77cb304762c8455a9f6b6a`. Per-query ranks (IDs only) are in `results.json`.
