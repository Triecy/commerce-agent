# P3b checklist: grounded answers and E4

**Gate:** nothing in P3b starts until the owner confirms `ANTHROPIC_API_KEY` is in `.env`.
Every paid step is estimated first and refused if it exceeds the remaining budget (NFR-4).

**Order (owner decision 2026-11-28; avoids paying for answers twice):**

1. [ ] **Draft the FR-K5 questions** (at least 150, about 20% unanswerable) with Claude via the
   Batch API; question text stays in `data/private/` (it can quote review text).
2. [ ] **Owner human-checks a subset** of the drafted questions and their evidence chunks.
3. [ ] **Re-run the retrieval metrics on the human-checked questions** (no LLM cost): Recall@k,
   MRR, nDCG@10 for all E3 window arms, including **BM25 + CE@20 vs BM25 + dense + CE@20** with
   paired bootstrap CIs.
4. [ ] **Fix the default retrieval in ADR-0014** (remove "provisional"), and update SPEC if
   needed.
5. [ ] Only then: **generate answers** (FR-K4, FR-K6, FR-K8) with the fixed retrieval, and
   **run the judge** (E4: judge calibration on owner labels, `make eval-e4`,
   `make eval-e4-report`), followed by the spend report and the end-of-P3 budget review.
