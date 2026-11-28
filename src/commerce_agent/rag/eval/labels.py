"""E3 retrieval labels built from item metadata, without any LLM call.

For a seeded sample of items, one sentence (8-25 words) is taken from the item's own
description or feature bullets. Only sentences that occur in exactly one item of the
catalog are used, so the source item is a defensible "correct" answer.

Two query sets share the same items:

* ``metadata``: the sentence as is. It sits verbatim in the index, which favors lexical
  retrieval (bias 1, stated in the report).
* ``heldout``: words of the item title (and their plurals) are removed, and every chunk
  of the target item that shares a word 5-gram with the sentence is **excluded** from the
  candidates, so the item must be found through its other chunks (title, other fields,
  reviews).

Both sets have one target item per query (bias 2: other valid items are not labeled).
A ``title_group`` (normalized title, platform words removed) gives a lenient variant in
which other editions of the same product also count. P3b re-runs the metrics on the
human-checked FR-K5 questions for a less biased comparison.

The query files contain catalog text and live in ``data/private/e3/``; only IDs and
checksums are committed.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from commerce_agent.rag.chunking import ItemDoc, Strategy

QuerySet = Literal["metadata", "heldout"]
Split = Literal["dev", "test"]

MIN_WORDS = 8
MAX_WORDS = 25
MIN_HELDOUT_WORDS = 5
SHINGLE = 5
DEV_SHARE = 0.25
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")
_BRACKETS = re.compile(r"[\(\[][^\)\]]*[\)\]]")
PLATFORM_WORDS = frozenset(
    [
        "pc",
        "mac",
        "windows",
        "ps1",
        "ps2",
        "ps3",
        "ps4",
        "ps5",
        "psp",
        "vita",
        "playstation",
        "xbox",
        "one",
        "series",
        "x",
        "s",
        "360",
        "nintendo",
        "switch",
        "wii",
        "u",
        "ds",
        "3ds",
        "gamecube",
        "gameboy",
        "game",
        "boy",
        "advance",
        "n64",
        "sega",
        "genesis",
        "dreamcast",
        "edition",
        "standard",
        "digital",
        "code",
        "physical",
        "version",
    ]
)


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def stem(word: str) -> str:
    """Light plural stripping, enough to catch "kart" vs "karts" when removing title words."""
    for suffix in ("es", "s"):
        if len(word) > 3 + len(suffix) - 1 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def title_group(title: str) -> str:
    """Normalized title: brackets and platform / edition words removed."""
    toks = [w for w in words(_BRACKETS.sub(" ", title)) if w not in PLATFORM_WORDS]
    return " ".join(toks) or title.lower().strip()


def candidate_sentences(item: ItemDoc) -> list[tuple[str, str]]:
    """``(field, sentence)`` pairs usable as queries, in a stable order."""
    out: list[tuple[str, str]] = []
    sources = [("description", s) for s in _SENTENCE.split(item.description)]
    for bullet in item.features.get("bullets") or []:
        sources += [("features", s) for s in _SENTENCE.split(str(bullet))]
    for fld, raw in sources:
        s = " ".join(raw.split())
        n = len(s.split())
        if not MIN_WORDS <= n <= MAX_WORDS or "http" in s.lower():
            continue
        if len(words(s)) < 0.7 * n:  # mostly symbols / numbers
            continue
        out.append((fld, s))
    return out


def shingles(tokens: Sequence[str], n: int = SHINGLE) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass(frozen=True, slots=True)
class LabeledQuery:
    qid: str
    query_set: QuerySet
    split: Split
    query: str
    target: str
    title_group: str
    source_field: str
    category_l2: str | None
    exclude: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _split_of(item_id: str, seed: int) -> Split:
    h = int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < DEV_SHARE else "test"


def build_labels(
    items: Sequence[ItemDoc],
    chunks_by_item: Mapping[Strategy, Mapping[str, Sequence[tuple[str, str]]]],
    *,
    n_items: int,
    seed: int,
) -> tuple[list[LabeledQuery], dict[str, int]]:
    """``chunks_by_item[strategy][item_id]`` = ``[(chunk_id, text), ...]``."""
    counts: Counter[str] = Counter()
    per_item: dict[str, list[tuple[str, str]]] = {}
    for item in items:
        cands = candidate_sentences(item)
        per_item[item.item_id] = cands
        counts.update({" ".join(words(s)) for _, s in cands})
    eligible = [
        it for it in items if any(counts[" ".join(words(s))] == 1 for _, s in per_item[it.item_id])
    ]
    rng = random.Random(seed)  # noqa: S311 - seeded sampling, not security
    sample = sorted(rng.sample(eligible, min(n_items, len(eligible))), key=lambda i: i.item_id)
    stats = {
        "catalog_items": len(items),
        "items_with_candidate_sentence": sum(1 for v in per_item.values() if v),
        "items_with_unique_sentence": len(eligible),
        "sampled_items": len(sample),
        "heldout_dropped": 0,
    }
    queries: list[LabeledQuery] = []
    for item in sample:
        unique = [(f, s) for f, s in per_item[item.item_id] if counts[" ".join(words(s))] == 1]
        item_rng = random.Random(f"{seed}:{item.item_id}")  # noqa: S311
        fld, sentence = item_rng.choice(unique)
        split = _split_of(item.item_id, seed)
        group = title_group(item.title)
        cat = item.category_path[1] if len(item.category_path) > 1 else None
        queries.append(
            LabeledQuery(
                f"m-{item.item_id}", "metadata", split, sentence, item.item_id, group, fld, cat
            )
        )
        title_stems = {stem(w) for w in words(item.title)}
        kept = [w for w in sentence.split() if not ({stem(t) for t in words(w)} & title_stems)]
        sent_shingles = shingles(words(sentence))
        exclude: dict[str, tuple[str, ...]] = {}
        remaining_ok = True
        for strategy, by_item in chunks_by_item.items():
            item_chunks = by_item.get(item.item_id, [])
            drop = tuple(
                sorted(cid for cid, text in item_chunks if shingles(words(text)) & sent_shingles)
            )
            exclude[strategy] = drop
            remaining_ok &= len(item_chunks) - len(drop) >= 1
        if len(kept) < MIN_HELDOUT_WORDS or not remaining_ok:
            stats["heldout_dropped"] += 1
            continue
        queries.append(
            LabeledQuery(
                f"h-{item.item_id}",
                "heldout",
                split,
                " ".join(kept),
                item.item_id,
                group,
                fld,
                cat,
                exclude,
            )
        )
    return queries, stats


def group_members(items: Iterable[ItemDoc]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for it in items:
        out.setdefault(title_group(it.title), set()).add(it.item_id)
    return out
