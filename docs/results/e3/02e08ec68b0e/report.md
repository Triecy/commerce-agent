# E3: retrieval ablation

Commit `02e08ec68b0e`, generated 2026-11-29T06:21:05Z on Apple M2, 8 cores, 16 GiB RAM, macOS-13.5-arm64-arm-64bit. No LLM was used.

## Findings

- **Default (provisional, ADR-0014): windows + in-process BM25 + cross-encoder on the top 20.**
  nDCG@10 0.956 on the metadata set and 0.091 on the heldout set; 0.20 s p50 / 0.26 s p95 end to
  end on this laptop CPU (BM25 3.5 ms, rerank 0.20 s), inside the 500 ms Flow Q retrieval budget
  of SPEC §7.3.
- **Contender: BM25 + dense RRF + cross-encoder on the top 20 ties the default.** Paired nDCG@10
  difference -0.004 [-0.011, +0.000] (metadata) and +0.003 [-0.004, +0.011] (heldout); Recall@10
  -0.003 [-0.008, +0.000] and +0.006 [-0.009, +0.020]. It costs about 17 ms more (0.22 s p50 /
  0.28 s p95; embedding 12.5 ms, ANN 9 ms). RRF weights tuned on dev: BM25 1, dense 0.5. These
  labels cannot separate the two; P3b decides on the human-checked FR-K5 questions, where
  paraphrased questions can show what the dense route adds.
- **Before reranking, fusing dense hurts.** BM25 + dense RRF alone: 0.757 vs 0.933 for BM25 alone
  on windows (metadata), 0.071 vs 0.075 (heldout). The same pattern as Postgres FTS + dense; the
  cross-encoder removes the loss.
- **The new default against the P3a default** (windows + hybrid with Postgres FTS + rerank 50,
  1.22 s p50 / 1.86 s p95): +0.007 [-0.004, +0.022] nDCG@10 (metadata) and +0.018 [+0.005,
  +0.031] (heldout), about 6 times faster. Reranking 50 BM25 candidates instead of 20 adds +0.009
  [+0.000, +0.019] (metadata) and +0.002 [-0.008, +0.013] (heldout) for 0.54 s p50, over budget.
- **Reranking 20 instead of 50 on the P3a hybrid pipeline is a measurable loss** (-0.006 [-0.014,
  -0.001] metadata, -0.012 [-0.023, -0.003] heldout against hybrid + rerank 50): windows split one
  item over several chunks, so a weak first stage needs more candidates. BM25 puts the target
  higher, so 20 candidates suffice.
- **Lexical + cross-encoder beats hybrid + cross-encoder on these labels.** FTS + cross-encoder
  (top 50) ties hybrid + cross-encoder (top 50) (identical item rank in 362 of 365 metadata
  queries); BM25 + cross-encoder beats both. Both label sets come from catalog sentences, which
  favor lexical matching (bias 1), so this does not show that dense retrieval is useless.
- **The bge query instruction helps dense retrieval only on the metadata set** (`kind` 0.402 →
  0.485, windows 0.342 → 0.430 nDCG@10; heldout unchanged) and does not help the full pipeline.
  Not adopted; available as `RetrievalConfig.query_prefix` for the P3b re-run.
- **The cross-encoder is the stage that helps most.** On windows it lifts hybrid RRF from 0.728 to
  0.949 nDCG@10 (metadata) and from 0.046 to 0.074 (heldout).
- **True BM25 beats Postgres `ts_rank`** (heldout 0.075 vs 0.044 on windows), and in process it
  takes 3 ms p50 over 369,834 windows against 0.62 s for the FTS query. FTS stays as the degraded
  fallback (SPEC §7.2, Q1) and does not fit the budget.
- **BM25 snapshot costs** (this run): 24.5 s to load 369,834 windows from Postgres and build the
  index; the freshness check (chunk-set checksum, an MD5 over every chunk) took 3.1 s. It runs at
  startup and on refresh, not per request; P4 has to keep it off the request path (a cheaper
  version marker is a P4 option). Memory: about 370 MB per process (scratch measurement, not
  recorded by E3).
- **Reviews matter when the item's own wording is removed.** Dropping review chunks lowers
  heldout nDCG@10 from 0.036 to 0.017; on the metadata set it makes no difference.
- **SQL category filters help** when the right category is known (oracle filter): about +0.03 on
  both sets.
- **HNSW recall rises with `ef_search` as it should**: top-10 overlap with exact search at `LIMIT
  10` is 0.798 / 0.896 / 0.946 / 0.970 for ef_search 40 / 100 / 200 / 400. The P3a comparison
  (40 above 100) was a measurement confound (see "did not work").
- **Determinism: one arm is not bit-for-bit reproducible.** Across the last four runs every arm
  reproduced its per-query ranks exactly, except the oracle-category ablation (filtered HNSW
  search with iterative scan): 6-17 of 982 queries changed rank between any two runs, moving
  metadata nDCG@10 between 0.784 and 0.785. Unfiltered HNSW, exact search, FTS, BM25 and the
  cross-encoder were identical. Latency varies by a few percent between runs.
- **The heldout task is very hard** for every arm (best Recall@10 0.154): absolute heldout
  numbers say little; the ordering of arms is what is informative.

## Method

- Corpus: `item_chunks` built by `make chunks` (ADR-0013): `kind` strategy 196,878 chunks, `window` strategy 369,834 chunks, over 25,612 items.
- Encoder `BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a:seq256`; reranker `cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a:len512`.
- Labels (no LLM): 500 sampled items (seed 20261126) out of 20,684 items that have a sentence (8-25 words, from the description or a feature bullet) found in no other item. Two query sets per item:
  - **metadata**: the sentence as is.
  - **heldout**: title words removed from the sentence, and every chunk of the target item sharing a word 5-gram with it excluded from the candidates, so the item must be found through its other chunks (18 items dropped: too few words left or no other chunk).
- Split by item hash: {"heldout/dev": 131, "heldout/test": 351, "metadata/dev": 135, "metadata/test": 365}. Only the hybrid RRF weights are tuned on dev (grid {"0.5:1": 0.24653049825724152, "1:0.5": 0.4020843406648138, "1:1": 0.35729504096094805, "1:2": 0.24653049825724152, "2:1": 0.4020843406648138}; chosen {"dense": 0.5, "fts": 1}); RRF k = 60, route depth 100, reranker depth 20 and `hnsw.ef_search` 100 were fixed in advance. All numbers below are on **test**.
- Item-level metrics: the chunk list is deduplicated to items in order; strict relevance is the source item only. 95% bootstrap CIs over queries; Δ columns are paired differences against hybrid RRF, or against the default where stated (`*` = CI excludes 0).
- Default arm (provisional, ADR-0014): `bm25+ce@20:window` (windows, in-process BM25, cross-encoder on the top 20); contender `bm25+dense+ce@20:window` (BM25 + dense RRF, weights tuned on dev: {"bm25": 1, "dense": 0.5}). The choice between them is made in P3b on the human-checked FR-K5 questions. `:prefix` arms encode the query with the bge query instruction from the model card (`Represent this sentence for searching relevant passages:`); passages are encoded without it.

## Results: metadata set (n = 365)

Main arms (`kind` chunking):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| BM25 (in-memory reference) | 0.967 [0.948, 0.984] | 0.981 [0.967, 0.995] | 0.903 [0.877, 0.927] | 0.922 [0.901, 0.942] | +0.169 [+0.138, +0.198] * |
| Postgres FTS (ts_rank) | 0.948 [0.926, 0.967] | 0.959 [0.940, 0.978] | 0.881 [0.854, 0.907] | 0.900 [0.876, 0.923] | +0.146 [+0.120, +0.172] * |
| Dense (pgvector HNSW) | 0.449 [0.403, 0.501] | 0.490 [0.441, 0.542] | 0.380 [0.338, 0.423] | 0.402 [0.358, 0.448] | -0.352 [-0.387, -0.315] * |
| Hybrid RRF (FTS + dense) | 0.852 [0.816, 0.885] | 0.934 [0.907, 0.959] | 0.699 [0.662, 0.736] | 0.754 [0.721, 0.785] | — |
| Hybrid + cross-encoder (top 20) | 0.918 [0.888, 0.942] | 0.937 [0.912, 0.959] | 0.868 [0.837, 0.894] | 0.883 [0.854, 0.907] | +0.129 [+0.099, +0.158] * |
| Hybrid + cross-encoder (top 50) | 0.926 [0.899, 0.951] | 0.937 [0.910, 0.959] | 0.874 [0.843, 0.902] | 0.888 [0.859, 0.913] | +0.135 [+0.103, +0.165] * |

Chunking strategy (`window`: 120-word windows, stride 90), lexical and hybrid pipelines with and without the cross-encoder:

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| bm25:window | 0.964 [0.942, 0.981] | 0.978 [0.962, 0.992] | 0.919 [0.896, 0.942] | 0.933 [0.913, 0.953] | +0.179 [+0.147, +0.208] * |
| fts:window | 0.953 [0.932, 0.973] | 0.967 [0.948, 0.984] | 0.909 [0.881, 0.933] | 0.923 [0.899, 0.944] | +0.169 [+0.139, +0.199] * |
| dense:window | 0.378 [0.329, 0.427] | 0.411 [0.359, 0.460] | 0.325 [0.284, 0.370] | 0.342 [0.298, 0.387] | -0.412 [-0.457, -0.368] * |
| hybrid:window | 0.852 [0.814, 0.885] | 0.945 [0.921, 0.967] | 0.661 [0.624, 0.701] | 0.728 [0.696, 0.761] | -0.026 [-0.057, +0.005] |
| Hybrid RRF (BM25 + dense), windows | 0.860 [0.825, 0.896] | 0.959 [0.934, 0.978] | 0.695 [0.657, 0.732] | 0.757 [0.723, 0.787] | +0.003 [-0.032, +0.036] |
| BM25 + cross-encoder (top 20), windows **(default, provisional)** | 0.984 [0.970, 0.995] | 0.984 [0.970, 0.995] | 0.947 [0.927, 0.966] | 0.956 [0.939, 0.972] | +0.203 [+0.170, +0.236] * |
| BM25 + cross-encoder (top 50), windows | 0.995 [0.986, 1.000] | 0.995 [0.986, 1.000] | 0.955 [0.937, 0.972] | 0.965 [0.950, 0.978] | +0.211 [+0.181, +0.243] * |
| BM25 + dense RRF + cross-encoder (top 20), windows (contender) | 0.981 [0.967, 0.995] | 0.981 [0.967, 0.995] | 0.943 [0.922, 0.962] | 0.953 [0.933, 0.969] | +0.199 [+0.166, +0.232] * |
| BM25 + dense RRF + cross-encoder (top 50), windows | 0.995 [0.986, 1.000] | 0.995 [0.986, 1.000] | 0.955 [0.937, 0.972] | 0.965 [0.950, 0.978] | +0.211 [+0.181, +0.243] * |
| FTS + cross-encoder (top 20), windows | 0.973 [0.956, 0.986] | 0.973 [0.956, 0.986] | 0.938 [0.915, 0.960] | 0.946 [0.927, 0.966] | +0.193 [+0.161, +0.225] * |
| FTS + cross-encoder (top 50), windows | 0.978 [0.962, 0.992] | 0.978 [0.962, 0.992] | 0.940 [0.918, 0.961] | 0.949 [0.930, 0.968] | +0.196 [+0.164, +0.227] * |
| Hybrid + cross-encoder (top 20), windows | 0.967 [0.948, 0.984] | 0.970 [0.951, 0.986] | 0.934 [0.911, 0.957] | 0.943 [0.922, 0.963] | +0.189 [+0.157, +0.221] * |
| Hybrid + cross-encoder (top 50), windows (P3a default) | 0.978 [0.962, 0.992] | 0.978 [0.962, 0.992] | 0.940 [0.918, 0.961] | 0.949 [0.930, 0.968] | +0.196 [+0.164, +0.227] * |
| Hybrid + cross-encoder (top 100), windows | 0.986 [0.973, 0.997] | 0.986 [0.973, 0.997] | 0.948 [0.928, 0.968] | 0.958 [0.940, 0.974] | +0.204 [+0.173, +0.235] * |

Default against the strongest alternatives (paired differences, alternative minus default; negative = the default is better):

| Arm | Δ Recall@10 | Δ MRR | Δ nDCG@10 |
|---|---|---|---|
| BM25 + dense RRF + cross-encoder (top 20), windows (contender) | -0.003 [-0.008, +0.000] | -0.004 [-0.011, -0.000] * | -0.004 [-0.011, +0.000] |
| BM25 + dense RRF + cross-encoder (top 50), windows | +0.011 [+0.003, +0.022] * | +0.007 [-0.001, +0.017] | +0.009 [+0.000, +0.019] |
| BM25 + cross-encoder (top 50), windows | +0.011 [+0.003, +0.022] * | +0.007 [-0.001, +0.017] | +0.009 [+0.000, +0.019] |
| Hybrid + cross-encoder (top 50), windows (P3a default) | -0.005 [-0.022, +0.008] | -0.008 [-0.022, +0.003] | -0.007 [-0.022, +0.004] |
| Hybrid + cross-encoder (top 20), windows | -0.014 [-0.030, +0.000] | -0.013 [-0.028, -0.001] * | -0.013 [-0.028, -0.001] * |
| Hybrid + cross-encoder (top 100), windows | +0.003 [-0.011, +0.016] | +0.001 [-0.014, +0.013] | +0.001 [-0.014, +0.015] |
| FTS + cross-encoder (top 20), windows | -0.011 [-0.025, +0.003] | -0.010 [-0.024, +0.002] | -0.010 [-0.024, +0.003] |
| FTS + cross-encoder (top 50), windows | -0.005 [-0.022, +0.008] | -0.008 [-0.022, +0.003] | -0.007 [-0.022, +0.004] |
| bm25:window | -0.005 [-0.014, +0.000] | -0.029 [-0.049, -0.010] * | -0.024 [-0.040, -0.010] * |
| Hybrid RRF (BM25 + dense), windows | -0.025 [-0.044, -0.011] * | -0.252 [-0.291, -0.214] * | -0.200 [-0.230, -0.169] * |
| fts:window | -0.016 [-0.033, -0.003] * | -0.038 [-0.063, -0.017] * | -0.034 [-0.054, -0.016] * |

bge query instruction (`:prefix`):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| Dense (pgvector HNSW) | 0.449 [0.403, 0.501] | 0.490 [0.441, 0.542] | 0.380 [0.338, 0.423] | 0.402 [0.358, 0.448] | -0.352 [-0.387, -0.315] * |
| dense:prefix | 0.534 [0.485, 0.586] | 0.592 [0.542, 0.644] | 0.456 [0.412, 0.503] | 0.485 [0.442, 0.532] | -0.269 [-0.304, -0.231] * |
| dense:window | 0.378 [0.329, 0.427] | 0.411 [0.359, 0.460] | 0.325 [0.284, 0.370] | 0.342 [0.298, 0.387] | -0.412 [-0.457, -0.368] * |
| dense:prefix:window | 0.468 [0.419, 0.521] | 0.507 [0.455, 0.559] | 0.411 [0.366, 0.461] | 0.430 [0.384, 0.480] | -0.324 [-0.368, -0.279] * |
| hybrid:window | 0.852 [0.814, 0.885] | 0.945 [0.921, 0.967] | 0.661 [0.624, 0.701] | 0.728 [0.696, 0.761] | -0.026 [-0.057, +0.005] |
| hybrid:prefix:window | 0.841 [0.803, 0.877] | 0.942 [0.920, 0.964] | 0.672 [0.634, 0.708] | 0.735 [0.704, 0.766] | -0.019 [-0.048, +0.010] |
| Hybrid + cross-encoder (top 20), windows | 0.967 [0.948, 0.984] | 0.970 [0.951, 0.986] | 0.934 [0.911, 0.957] | 0.943 [0.922, 0.963] | +0.189 [+0.157, +0.221] * |
| hybrid+ce@20:prefix:window | 0.959 [0.940, 0.978] | 0.962 [0.942, 0.978] | 0.925 [0.899, 0.949] | 0.934 [0.910, 0.955] | +0.180 [+0.147, +0.211] * |

Other ablations (`kind` chunking): true BM25 fused with dense, no review chunks, an oracle category filter (the target's level-2 category, FR-K2 filters), reranker depth, exact vs HNSW dense:

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| Hybrid RRF (BM25 + dense) | 0.871 [0.838, 0.904] | 0.948 [0.926, 0.970] | 0.703 [0.666, 0.741] | 0.760 [0.729, 0.792] | +0.006 [-0.014, +0.029] |
| hybrid:no-reviews | 0.847 [0.811, 0.879] | 0.923 [0.896, 0.948] | 0.698 [0.661, 0.735] | 0.749 [0.715, 0.781] | -0.004 [-0.022, +0.015] |
| hybrid:oracle-category | 0.873 [0.840, 0.903] | 0.956 [0.934, 0.975] | 0.732 [0.694, 0.771] | 0.784 [0.752, 0.816] | +0.028 [+0.010, +0.047] * |
| Hybrid + cross-encoder (top 100) | 0.937 [0.910, 0.959] | 0.945 [0.920, 0.967] | 0.877 [0.846, 0.904] | 0.893 [0.865, 0.918] | +0.139 [+0.107, +0.170] * |
| Dense, exact search | 0.477 [0.427, 0.529] | 0.526 [0.477, 0.578] | 0.402 [0.360, 0.445] | 0.426 [0.385, 0.471] | -0.328 [-0.363, -0.290] * |

Top-k (default): Recall@1 0.915 [0.885, 0.945], @5 0.984 [0.970, 0.995], @10 0.984 [0.970, 0.995], @20 0.986 [0.975, 0.997].
Lenient (any edition in the title group counts), default: Recall@10 0.984 [0.970, 0.995], MRR 0.954 [0.936, 0.971].

## Results: heldout set (n = 351)

Main arms (`kind` chunking):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| BM25 (in-memory reference) | 0.074 [0.048, 0.105] | 0.100 [0.071, 0.134] | 0.049 [0.033, 0.069] | 0.059 [0.040, 0.081] | +0.023 [+0.006, +0.041] * |
| Postgres FTS (ts_rank) | 0.034 [0.017, 0.054] | 0.043 [0.023, 0.066] | 0.021 [0.011, 0.034] | 0.024 [0.012, 0.039] | -0.011 [-0.025, +0.001] |
| Dense (pgvector HNSW) | 0.046 [0.026, 0.068] | 0.066 [0.040, 0.091] | 0.027 [0.016, 0.041] | 0.034 [0.020, 0.049] | -0.002 [-0.018, +0.014] |
| Hybrid RRF (FTS + dense) | 0.046 [0.026, 0.068] | 0.060 [0.037, 0.085] | 0.031 [0.017, 0.047] | 0.036 [0.020, 0.053] | — |
| Hybrid + cross-encoder (top 20) | 0.057 [0.034, 0.083] | 0.068 [0.043, 0.097] | 0.039 [0.024, 0.057] | 0.045 [0.028, 0.064] | +0.009 [+0.002, +0.017] * |
| Hybrid + cross-encoder (top 50) | 0.057 [0.034, 0.083] | 0.071 [0.046, 0.100] | 0.043 [0.026, 0.061] | 0.048 [0.029, 0.068] | +0.012 [+0.002, +0.023] * |

Chunking strategy (`window`: 120-word windows, stride 90), lexical and hybrid pipelines with and without the cross-encoder:

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| bm25:window | 0.091 [0.063, 0.125] | 0.137 [0.103, 0.177] | 0.061 [0.043, 0.081] | 0.075 [0.054, 0.098] | +0.039 [+0.019, +0.062] * |
| fts:window | 0.060 [0.037, 0.088] | 0.077 [0.051, 0.108] | 0.036 [0.022, 0.053] | 0.044 [0.027, 0.063] | +0.008 [-0.009, +0.027] |
| dense:window | 0.046 [0.026, 0.068] | 0.066 [0.040, 0.091] | 0.035 [0.021, 0.050] | 0.039 [0.024, 0.056] | +0.003 [-0.017, +0.022] |
| hybrid:window | 0.063 [0.040, 0.091] | 0.074 [0.051, 0.103] | 0.043 [0.027, 0.062] | 0.046 [0.030, 0.067] | +0.011 [-0.007, +0.030] |
| Hybrid RRF (BM25 + dense), windows | 0.083 [0.057, 0.111] | 0.128 [0.094, 0.165] | 0.060 [0.043, 0.080] | 0.071 [0.051, 0.093] | +0.035 [+0.015, +0.056] * |
| BM25 + cross-encoder (top 20), windows **(default, provisional)** | 0.114 [0.083, 0.148] | 0.145 [0.111, 0.185] | 0.079 [0.056, 0.104] | 0.091 [0.067, 0.119] | +0.056 [+0.035, +0.080] * |
| BM25 + cross-encoder (top 50), windows | 0.125 [0.094, 0.162] | 0.154 [0.117, 0.197] | 0.079 [0.057, 0.103] | 0.093 [0.070, 0.121] | +0.057 [+0.038, +0.081] * |
| BM25 + dense RRF + cross-encoder (top 20), windows (contender) | 0.120 [0.088, 0.157] | 0.151 [0.117, 0.191] | 0.081 [0.059, 0.106] | 0.094 [0.070, 0.120] | +0.058 [+0.037, +0.080] * |
| BM25 + dense RRF + cross-encoder (top 50), windows | 0.125 [0.094, 0.162] | 0.148 [0.114, 0.191] | 0.079 [0.058, 0.103] | 0.091 [0.067, 0.118] | +0.055 [+0.036, +0.079] * |
| FTS + cross-encoder (top 20), windows | 0.083 [0.057, 0.114] | 0.088 [0.063, 0.120] | 0.053 [0.034, 0.075] | 0.060 [0.040, 0.084] | +0.024 [+0.007, +0.045] * |
| FTS + cross-encoder (top 50), windows | 0.091 [0.063, 0.123] | 0.108 [0.077, 0.145] | 0.061 [0.040, 0.084] | 0.071 [0.048, 0.096] | +0.035 [+0.018, +0.057] * |
| Hybrid + cross-encoder (top 20), windows | 0.080 [0.054, 0.108] | 0.091 [0.065, 0.123] | 0.055 [0.036, 0.077] | 0.061 [0.041, 0.085] | +0.026 [+0.009, +0.044] * |
| Hybrid + cross-encoder (top 50), windows (P3a default) | 0.091 [0.063, 0.123] | 0.111 [0.080, 0.148] | 0.065 [0.043, 0.089] | 0.074 [0.050, 0.100] | +0.038 [+0.019, +0.061] * |
| Hybrid + cross-encoder (top 100), windows | 0.097 [0.068, 0.128] | 0.120 [0.085, 0.154] | 0.067 [0.046, 0.091] | 0.077 [0.053, 0.103] | +0.041 [+0.024, +0.063] * |

Default against the strongest alternatives (paired differences, alternative minus default; negative = the default is better):

| Arm | Δ Recall@10 | Δ MRR | Δ nDCG@10 |
|---|---|---|---|
| BM25 + dense RRF + cross-encoder (top 20), windows (contender) | +0.006 [-0.009, +0.020] | +0.002 [-0.004, +0.011] | +0.003 [-0.004, +0.011] |
| BM25 + dense RRF + cross-encoder (top 50), windows | +0.003 [-0.020, +0.026] | +0.000 [-0.008, +0.010] | -0.000 [-0.010, +0.011] |
| BM25 + cross-encoder (top 50), windows | +0.009 [-0.011, +0.031] | +0.000 [-0.008, +0.009] | +0.002 [-0.008, +0.013] |
| Hybrid + cross-encoder (top 50), windows (P3a default) | -0.034 [-0.060, -0.009] * | -0.014 [-0.025, -0.004] * | -0.018 [-0.031, -0.005] * |
| Hybrid + cross-encoder (top 20), windows | -0.054 [-0.085, -0.026] * | -0.023 [-0.038, -0.010] * | -0.030 [-0.048, -0.014] * |
| Hybrid + cross-encoder (top 100), windows | -0.026 [-0.051, +0.000] | -0.011 [-0.023, +0.001] | -0.014 [-0.028, -0.000] * |
| FTS + cross-encoder (top 20), windows | -0.057 [-0.085, -0.031] * | -0.025 [-0.041, -0.011] * | -0.031 [-0.049, -0.016] * |
| FTS + cross-encoder (top 50), windows | -0.037 [-0.063, -0.011] * | -0.017 [-0.029, -0.007] * | -0.020 [-0.034, -0.008] * |
| bm25:window | -0.009 [-0.020, +0.003] | -0.018 [-0.033, -0.004] * | -0.016 [-0.029, -0.004] * |
| Hybrid RRF (BM25 + dense), windows | -0.017 [-0.037, +0.003] | -0.019 [-0.037, -0.002] * | -0.020 [-0.037, -0.005] * |
| fts:window | -0.068 [-0.103, -0.040] * | -0.042 [-0.064, -0.023] * | -0.048 [-0.071, -0.028] * |

bge query instruction (`:prefix`):

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| Dense (pgvector HNSW) | 0.046 [0.026, 0.068] | 0.066 [0.040, 0.091] | 0.027 [0.016, 0.041] | 0.034 [0.020, 0.049] | -0.002 [-0.018, +0.014] |
| dense:prefix | 0.040 [0.020, 0.063] | 0.048 [0.028, 0.071] | 0.033 [0.018, 0.051] | 0.034 [0.018, 0.053] | -0.002 [-0.019, +0.017] |
| dense:window | 0.046 [0.026, 0.068] | 0.066 [0.040, 0.091] | 0.035 [0.021, 0.050] | 0.039 [0.024, 0.056] | +0.003 [-0.017, +0.022] |
| dense:prefix:window | 0.060 [0.037, 0.085] | 0.077 [0.051, 0.105] | 0.035 [0.022, 0.050] | 0.042 [0.026, 0.060] | +0.007 [-0.012, +0.025] |
| hybrid:window | 0.063 [0.040, 0.091] | 0.074 [0.051, 0.103] | 0.043 [0.027, 0.062] | 0.046 [0.030, 0.067] | +0.011 [-0.007, +0.030] |
| hybrid:prefix:window | 0.066 [0.043, 0.094] | 0.071 [0.048, 0.100] | 0.038 [0.025, 0.054] | 0.043 [0.027, 0.061] | +0.007 [-0.010, +0.024] |
| Hybrid + cross-encoder (top 20), windows | 0.080 [0.054, 0.108] | 0.091 [0.065, 0.123] | 0.055 [0.036, 0.077] | 0.061 [0.041, 0.085] | +0.026 [+0.009, +0.044] * |
| hybrid+ce@20:prefix:window | 0.080 [0.054, 0.108] | 0.091 [0.063, 0.123] | 0.055 [0.035, 0.077] | 0.061 [0.041, 0.085] | +0.026 [+0.010, +0.044] * |

Other ablations (`kind` chunking): true BM25 fused with dense, no review chunks, an oracle category filter (the target's level-2 category, FR-K2 filters), reranker depth, exact vs HNSW dense:

| Arm | Recall@5 | Recall@10 | MRR | nDCG@10 | Δ nDCG@10 vs hybrid |
|---|---|---|---|---|---|
| Hybrid RRF (BM25 + dense) | 0.083 [0.054, 0.114] | 0.097 [0.068, 0.131] | 0.050 [0.033, 0.071] | 0.058 [0.039, 0.080] | +0.022 [+0.006, +0.040] * |
| hybrid:no-reviews | 0.020 [0.006, 0.037] | 0.028 [0.011, 0.048] | 0.016 [0.007, 0.028] | 0.017 [0.007, 0.031] | -0.018 [-0.034, -0.004] * |
| hybrid:oracle-category | 0.083 [0.052, 0.115] | 0.109 [0.078, 0.141] | 0.055 [0.036, 0.075] | 0.063 [0.042, 0.086] | +0.027 [+0.015, +0.041] * |
| Hybrid + cross-encoder (top 100) | 0.068 [0.043, 0.097] | 0.091 [0.063, 0.123] | 0.050 [0.032, 0.071] | 0.057 [0.038, 0.079] | +0.021 [+0.009, +0.035] * |
| Dense, exact search | 0.048 [0.028, 0.071] | 0.068 [0.043, 0.097] | 0.031 [0.018, 0.046] | 0.037 [0.022, 0.054] | +0.001 [-0.016, +0.019] |

Top-k (default): Recall@1 0.051 [0.028, 0.074], @5 0.114 [0.083, 0.148], @10 0.145 [0.111, 0.185], @20 0.165 [0.128, 0.208].
Lenient (any edition in the title group counts), default: Recall@10 0.171 [0.134, 0.211], MRR 0.104 [0.078, 0.130].

## HNSW vs exact search

Share of the exact top-10 chunks (cosine, `kind`, test queries) that HNSW returns, by `hnsw.ef_search`, querying `LIMIT 10`: 100: 0.896, 200: 0.946, 40: 0.797, 400: 0.970.

As served (ef_search 100, `LIMIT 100`, iterative scan `relaxed_order`, top 10 of the re-sorted rows): 0.899 (paired difference to `LIMIT 10`: +0.003 [+0.002, +0.004] *). With iterative scan on, a `LIMIT` above `ef_search` makes pgvector run extra scan rounds until it has enough rows, so a low `ef_search` with `LIMIT 100` explores more of the graph than its name suggests. The P3a report compared ef_search 40 and 100 both at `LIMIT 100`, which is why 40 looked better (0.912 vs 0.899); at equal `LIMIT` recall rises with ef_search, as expected.

## Latency per stage

Sequential, warm, on Apple M2, 8 cores, 16 GiB RAM, macOS-13.5-arm64-arm-64bit; Postgres in Docker (Colima) on the same machine; CPU only. Milliseconds, p50 / p95.

| Pipeline | embed | fts | ann | bm25 | fuse | rerank | total |
|---|---|---|---|---|---|---|---|
| bm25+ce@20:window | — | — | — | 3.5 / 4.8 | — | 196.4 / 255.2 | 200.4 / 258.7 |
| bm25+ce@50:window | — | — | — | 4.0 / 5.8 | — | 534.5 / 691.9 | 537.5 / 695.6 |
| bm25+dense+ce@20:window | 12.5 / 14.1 | — | 9.2 / 18.2 | 4.0 / 5.4 | 0.2 / 0.2 | 192.4 / 246.2 | 217.2 / 277.3 |
| bm25+dense+ce@50:window | 14.3 / 18.6 | — | 10.2 / 27.7 | 5.1 / 8.3 | 0.2 / 0.3 | 619.1 / 865.3 | 650.9 / 902.8 |
| bm25:window | — | — | — | 3.2 / 4.7 | — | — | 3.2 / 4.7 |
| dense | 9.9 / 11.9 | — | 7.3 / 28.4 | — | — | — | 17.5 / 39.9 |
| fts | — | 377.3 / 663.2 | — | — | — | — | 377.3 / 663.2 |
| fts+ce@20:window | — | 595.5 / 1145.6 | — | — | — | 194.9 / 261.9 | 792.2 / 1386.2 |
| fts:window | — | 619.0 / 1248.2 | — | — | — | — | 619.0 / 1248.2 |
| hybrid+ce@50 | 12.8 / 15.9 | 421.8 / 749.3 | 10.4 / 14.3 | — | 0.2 / 0.2 | 1275.4 / 1739.4 | 1721.5 / 2455.0 |
| hybrid+ce@50:window | 13.1 / 17.4 | 675.0 / 1219.0 | 19.9 / 56.6 | — | 0.2 / 0.2 | 512.3 / 662.6 | 1216.2 / 1862.2 |

`fts*` and `hybrid*` pipelines use Postgres FTS, the degraded fallback of the lexical route; `bm25*` pipelines use the in-process BM25 snapshot (`bm25:k1=1.2:b=0.75:t1`, 369,834 windows, built in 24.5 s including the load from Postgres). The freshness check (chunk-set checksum query) took 3103 ms; it runs at startup and on refresh, not per request.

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
- **P3a HNSW recall comparison was confounded (corrected after review).** The P3a report put
  `ef_search` 40 above 100 (top-10 overlap with exact search 0.912 vs 0.899), which cannot be a
  real effect. Both had been measured with `LIMIT 100` and `hnsw.iterative_scan = relaxed_order`:
  when the `LIMIT` is above `ef_search`, pgvector runs extra scan rounds until it has enough rows,
  so the "ef_search 40" query explored more of the graph than the "ef_search 100" one (even
  `ef_search` 10 reached 0.896 that way). The difference was real, not sampling noise (paired
  −0.013 [−0.017, −0.010], 89 of 716 queries differ). With `LIMIT 10`, or with iterative scan off,
  recall rises with `ef_search` as expected (scratch probe: 10 → 0.573, 40 → 0.798, 100 → 0.897,
  200 → 0.947, 400 → 0.971). E3 now measures the curve at `LIMIT 10` and reports the served
  configuration separately.

## Reproduce

```bash
make up && make data && make chunks   # once
make eval-e3
```

Query file (private, contains catalog text): `data/private/e3/queries.jsonl.gz`, SHA-256 `3d0d0f3325e323ff67433e1a63289ad01bd87422fe77cb304762c8455a9f6b6a`. Per-query ranks (IDs only) are in `results.json`.
