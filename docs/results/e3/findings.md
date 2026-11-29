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
