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
