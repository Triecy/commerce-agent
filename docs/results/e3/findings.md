- **Default: windows + hybrid RRF + cross-encoder on the top 50** (provisional, ADR-0014). nDCG@10
  0.949 [0.930, 0.968] on the metadata set and 0.074 [0.050, 0.100] on the heldout set; 1.16 s p50
  / 1.80 s p95 end to end on this laptop CPU (FTS 0.62 s, rerank 0.50 s).
- **Reranking 20 instead of 50 windows is a measurable loss**, so the default stays at 50:
  -0.006 [-0.014, -0.001] nDCG@10 (metadata) and -0.012 [-0.023, -0.003] (heldout), paired. It is
  about 340 ms faster (rerank 0.20 s vs 0.50 s p50). The P3a statement "20 and 50 are equal"
  holds for `kind` chunks only; windows need more candidates because one item's text is split
  over several windows. Reranking 100 adds +0.008 [+0.000, +0.019] (metadata) and +0.004
  [-0.003, +0.012] (heldout) for twice the rerank time.
- **Hybrid + cross-encoder is not better than lexical + cross-encoder on these labels.**
  - FTS + cross-encoder (top 50) ties the default: identical item rank in 362 of 365 metadata
    queries (difference +0.000) and -0.003 [-0.007, +0.000] on heldout. Once the cross-encoder
    reorders the top 50, the dense route changes nothing measurable.
  - **BM25 + cross-encoder (top 50) beats the default**: +0.015 [+0.005, +0.031] nDCG@10
    (metadata) and +0.020 [+0.008, +0.032] (heldout); Recall@10 +0.016 / +0.043. At top 20 it
    still beats the default on heldout (+0.018 [+0.005, +0.031]) and ties it on metadata
    (+0.007 [-0.004, +0.022]).
  - Why the default stays hybrid for now: BM25 is an in-memory reference, not on the serving path
    (Postgres `ts_rank` has no IDF, which is the weak link), and both label sets are built from
    catalog sentences, which favor lexical matching (bias 1). Dense retrieval costs about 25 ms
    and is the only route that can match a paraphrased shopper question; dropping it would be
    decided on labels that cannot test that. The P3b re-run on human-checked questions decides
    between hybrid and lexical-only, and a BM25 route is proposed for approval (latency below).
- **The bge query instruction helps dense retrieval only on the metadata set**: `kind` 0.402 →
  0.485, windows 0.342 → 0.430 nDCG@10; heldout unchanged (0.034 → 0.034, 0.039 → 0.042). In the
  full pipeline it does not help: hybrid + cross-encoder (top 20) on windows -0.009 [-0.020,
  -0.002] (metadata) and +0.000 [-0.003, +0.003] (heldout). Not adopted; the prefix is available
  as `RetrievalConfig.query_prefix` for the P3b re-run.
- **The cross-encoder is the stage that helps most.** On `kind` chunks it lifts hybrid RRF from
  0.754 to 0.888 nDCG@10 (metadata) and from 0.036 to 0.048 (heldout); on windows from 0.728 to
  0.949 and from 0.046 to 0.074.
- **Hybrid RRF alone does not beat lexical search here.** Metadata nDCG@10: FTS 0.900, BM25 0.922,
  hybrid 0.754; fusing the much weaker dense route (0.402) pulls the verbatim match down, even
  with the dense weight halved on dev (fts 1, dense 0.5).
- **True BM25 beats Postgres `ts_rank`**, most where wording differs (heldout 0.059 vs 0.024 on
  `kind`, 0.075 vs 0.044 on windows), and it is far faster in process: 3 ms p50 over 369,834
  windows vs 0.62 s for the FTS query (sorting every OR match by `ts_rank`).
- **Reviews matter when the item's own wording is removed.** Dropping review chunks lowers
  heldout nDCG@10 from 0.036 to 0.017; on the metadata set it makes no difference.
- **SQL category filters help** when the right category is known (oracle filter): about +0.03 on
  both sets.
- **HNSW recall rises with `ef_search` as it should**: top-10 overlap with exact search at `LIMIT
  10` is 0.798 / 0.896 / 0.946 / 0.970 for ef_search 40 / 100 / 200 / 400. The P3a comparison
  (40 above 100) was a measurement confound, explained in the HNSW section and under "did not
  work". Dense search takes 17 ms, so ef_search 200 would be affordable; it was not adopted
  because dense contributes little after reranking on these labels.
- **The heldout task is very hard** for every arm (best Recall@10 0.154, BM25 + cross-encoder):
  absolute heldout numbers say little; the ordering of arms is what is informative.
- **Latency is dominated by Postgres FTS and the cross-encoder.** Measured in this run (p50 / p95):
  default 1.16 / 1.80 s; hybrid + cross-encoder top 20 on windows 0.83 / 1.43 s; BM25 in process
  + cross-encoder top 20 on windows 0.21 / 0.26 s and top 50 0.57 / 0.81 s (BM25 search 3-4 ms;
  the rest is fetching texts and cross-encoding). Only the BM25 + top-20 pipeline fits the 500 ms
  Flow Q retrieval budget of SPEC §7.3.
