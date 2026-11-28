# ADR-0013: RAG chunking and the per-item review cap

- Status: Accepted
- Date: 2026-11-26
- Spec reference: SPEC.md §5.4 (review-text rule), §6.3 (FR-K1, FR-K2), data card §8

## Context

FR-K1 asks for chunks by kind (title, description, features, reviews). Reviews are the
only source of first-hand experience (durability, complaints, what owners like), but they
are very unevenly spread: per item, the median is 50 reviews and the top 1% of items have
at least 1,780 (data card §8). Embedding all of them would let a few head items dominate
the index and the embedding time. A cap is needed, and the rule that picks the capped
reviews must be deterministic and must not tilt what the assistant "hears" about an item.

Measured on the 25,612 catalog items before deciding (3,955,684 raw reviews, all users):

| Reviews of at least 100 characters per item | Share of items |
|---|---|
| ≥ 1 | 100% |
| ≥ 3 | 99.5% |
| ≥ 5 | 97.7% |
| ≥ 8 | 92.0% |
| ≥ 10 | 87.4% |

- Total eligible reviews: 2,321,807. Embedded at cap 5 / 8 / 10: about 127k / 199k / 245k.
- Embedding throughput on the owner's CPU (bge-small, 256 tokens): about 70–140 chunks/s.
- In 60% of an item's eligible reviews (median), the helpful-vote count is 0.
- **Helpful-first alone**, top 5: mean rating 3.81 vs 3.86 for all eligible reviews; share
  rated ≤ 2 stars 21.5% vs 21.5%. Votes did not make the picks more positive here, but
  they made them **older** (median year 2016.3 vs 2017.2), and only **58.4%** of items got
  at least one low-rated review in their top 5, although **88.1%** have one available.

## Decision

1. **Chunks by kind** (`strategy = 'kind'`): one chunk each for the title (plus brand),
   the feature bullets and details, the description, and one chunk per selected review
   (review title + text). Field boundaries are kept, so FR-K8 can later wrap review
   chunks as untrusted data. A second strategy, **fixed-size windows** (`strategy =
   'window'`, 120 words, stride 90, over the same text), exists only for the E3 ablation.
2. **Review cap: 5 per item.** 97.7% of items fill all five slots; five reviews give a
   generator several independent voices without the head items dominating; the
   embedding time stays reasonable on a laptop CPU. Larger caps can be tested later
   against the human-checked FR-K5 questions (P3b), not against metadata-only labels.
3. **Selection rule** (deterministic; implemented in `rag/chunking.py`, a reference
   function plus a streaming version that is tested to agree with it):
   1. Eligible: stripped text of at least 100 characters (median review length is 130,
      so very short "great game" reviews carry little evidence). Identical texts count
      once (the best-ranked copy).
   2. Rank by helpful votes (desc), then **newer first**, then user ID. Newer-first on ties
      counters the age bias of votes, which matters because most reviews have no votes.
   3. Take the top 5. If none of them is rated ≤ 2 stars and the item has an eligible
      low-rated review, the best-ranked low-rated review **replaces the fifth pick**.
4. **Storage.** Chunks live in `item_chunks` (migration 0002) in the local database only;
   review chunks keep rating, helpful votes, timestamp and a hashed source reference in
   `meta` (no user ID). The selection is also written to
   `data/private/rag/review_selection.jsonl.gz` (git-ignored); only counts, aggregates and
   its SHA-256 are committed (`docs/results/p3-chunk-stats.json`).
5. **Embeddings**: the P2 encoder (bge-small-en-v1.5, pinned revision, CPU), sharded in the
   on-disk cache so an interrupted `make chunks` resumes.

## Consequences

- The low-rated guarantee **over-represents** criticism relative to the review population
  on purpose: an assistant that never sees a complaint cannot report one. Measured after
  `make chunks` (2026-11-27): share rated ≤ 2 stars 27.4% in the selection vs 21.5% of
  eligible reviews; mean rating 3.62 vs 3.86; every one of the 22,554 items with an
  eligible low-rated review has one selected. Newer-first on ties did not remove the age
  bias (median year 2016.38 vs 2017.25). Recorded in `docs/results/p3-chunk-stats.json`
  and the data card, so it is visible, not hidden.
- 595 items (2.3%) have fewer than five eligible reviews and get fewer chunks; 12 have none.
- Result: 196,878 `kind` chunks (126,938 of them reviews) and 369,834 `window` chunks.
- Loading 370k rows with per-row HNSW maintenance exceeded a 10-minute statement timeout;
  large loads now drop and rebuild the strategy's HNSW index once inside the load
  transaction (serial build, 1 GB `maintenance_work_mem`, because a parallel build needs
  more `/dev/shm` than Docker's 64 MB default). An integration test checks the rebuilt
  index still matches migration 0002.
- Reviews from any user are used (not only the 5-core users). This is fine for RAG, which
  predicts nothing about interactions; recommendation (ADR-0012) still never embeds
  reviews.
- Changing the cap or the rule changes chunk IDs and vectors; `make chunks` replaces the
  affected rows in one transaction, and E3 / E4 must be re-run.

## Alternatives considered

- **Helpful votes only**: older picks and no critical voice for 30% of items (see above).
- **Random sample with a seed**: unbiased in rating and age, but ignores the community's own
  quality signal and is harder to explain item by item.
- **Stratified by rating** (for example one per star level): forces 1-star reviews into
  items that are overwhelmingly liked, which misrepresents them more than one guaranteed
  slot does.
- **Cap 8 or 10**: 1.6–1.9 times the chunks and embedding time, for a gain that metadata-
  derived E3 labels cannot measure.
