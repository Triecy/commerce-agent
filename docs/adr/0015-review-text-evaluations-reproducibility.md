# ADR-0015: Reproducing evaluations whose inputs contain review text

- Status: Accepted (owner decision, 2026-11-26)
- Date: 2026-11-26
- Spec reference: SPEC.md §1.6 (Definition of Done, item 4), §5.4 (review-text rule), §8.1 (E4), ADR-0006, ADR-0009

## Context

Definition of Done item 4 asks that one `make` command reproduces each result from a clean
checkout. E4 (and later the E5 pilot) cannot fully meet that:

- Their inputs (evaluation questions, retrieved chunks) and the LLM prompt→response cache
  contain review text, which must never be committed (SPEC §5.4).
- Re-generating answers and judge labels without the cache means paid Claude calls, and
  the 5.5 models do not accept sampling parameters, so a re-run is not byte-identical.

## Decision

1. **Replay from the local cache.** `make eval-e4` replays every LLM call from the on-disk
   cache (`data/cache/llm/`) with zero real calls. If entries are missing it falls back to
   a budget-guarded re-run (NFR-4 preflight against the E4 cap), and the report says how
   many calls were re-made.
2. **Committed scored records.** Every scored item is committed as a record with IDs and
   numbers only: question ID, retrieved and cited chunk IDs, judge labels per claim,
   abstention flags, failure type, token counts. No question, answer, chunk or review text.
3. **Clean-checkout reproduction of the numbers.** `make eval-e4-report` recomputes every
   E4 table and confidence interval from the committed records alone; a clean checkout
   needs no data, no cache and no key for it.
4. This is an **explicit exception to Definition of Done item 4**, recorded in SPEC §1.6:
   for E4 and the E5 pilot, item 4 is met by (2) + (3) for the numbers and by (1) for the
   full pipeline on the owner's machine. The report states this limitation.

## Consequences

- A reviewer can verify every number and CI from the repository, but cannot re-run the
  generation without the owner's local cache or new paid calls.
- The committed records must be checked for text before each commit (a unit test asserts
  that the record schema has no free-text fields).
- E3 is unaffected: it uses no LLM, and its query text (catalog prose) stays in
  `data/private/e3/`; `make eval-e3` re-creates it from the local database.
