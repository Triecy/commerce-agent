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
