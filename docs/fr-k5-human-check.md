# FR-K5 human check: instructions

You are checking questions that Claude drafted for the shopping-assistant evaluation (FR-K5).
Your decisions decide which questions the retrieval re-run and E4 use. The file is private
because it quotes review text.

- **File to edit:** `data/private/fr-k5/human_check.csv` (open it in Numbers, Excel or VS Code;
  save it back as **CSV, UTF-8**, same name, same columns).
- **Full product text, if you need it:** `data/private/fr-k5/item_texts.md`. Search it for the
  row number (`## Row 17`). It shows exactly what the drafter saw.
- **How many:** the rows are in random order. Work **from the top** and stop where you like, but
  please do **at least the first 150 rows** (about 120 answerable and 30 unanswerable; roughly
  45-60 minutes). More rows give tighter confidence intervals. Leave unchecked rows blank.

## What each row is

| Column | Meaning |
|---|---|
| `type` | `named` (names the product), `unnamed` (describes it without naming it), `unanswerable` (the answer is not in the product text) |
| `product` | Catalog title, for context only |
| `question` | The drafted shopper question |
| `reference_answer_or_missing_info` | The short correct answer; for `unanswerable`, `MISSING:` and what is missing |
| `evidence` | Verbatim quotes and their source (`[features]`, `[review_2]`, ...). Every quote has already been checked automatically against the product text |
| `flags` | Automatic warnings (below); not a decision |

## Your decision: write one word in `decision`

**`accept`**: keep the row as it is. Accept when all of these hold:
1. A real shopper could plausibly ask this question, and it asks one clear thing.
2. **Answerable rows:** the reference answer is correct, and the evidence quotes support all of
   it. An answer drawn from reviews is fine if it says that reviewers report it.
3. **Unnamed rows:** the details are specific enough that this product is a reasonable answer.
   Other products may also fit; that is acceptable.
4. **Unanswerable rows:** the product text does not answer it (check `item_texts.md` if you are
   unsure) and it is something the text could reasonably have covered. Accept even if you know
   the real-world answer: what counts is whether *this text* contains it.

**`edit`**: the row is worth keeping but needs a small fix. Put the corrected text in
`edited_question` and/or `edited_answer`; leave the original columns unchanged. Typical edits:
awkward or unnatural wording, a question that asks two things, an answer that is slightly too
broad or misses a qualifier. You cannot change the evidence; if the evidence is wrong, reject.

**`reject`**: drop the row. Reject when:
- the answer is wrong, or not supported by the quotes;
- the question is trivial, unnatural, ambiguous, or could not be answered from any product text;
- an `unnamed` question gives the product's name away, or is so vague it fits hundreds of items;
- an `unanswerable` question is actually answered by the text, or is absurd or a matter of opinion.

`note` is optional: a few words on why (helps the error analysis, FR-K7).

## Flags

| Flag | Meaning | What to do |
|---|---|---|
| `copies_text` | The question copies 6+ consecutive words of the product text | Fine if natural; edit if it reads like pasted catalog text |
| `names_product` | An `unnamed` question contains two consecutive title words | Reject if it gives the product away; accept if the words are generic (for example "wireless headset") |
| `quote_source_corrected` | The quote was found in a different source than the drafter named | Nothing to do; the source shown is the correct one |

## When you are done

Save the CSV and tell Claude. Claude then validates the file (unknown words in `decision` or an
`edit` with no edited text are reported back to you), and runs the retrieval comparison on the
`accept` and `edit` answerable rows.
