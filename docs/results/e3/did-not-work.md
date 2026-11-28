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
