"""FR-K5 question drafting: sampling, quote checks, window mapping, evaluation set (offline)."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path

import pytest

from commerce_agent.common.llm.cache import ResponseCache
from commerce_agent.common.llm.client import LLMClient
from commerce_agent.common.llm.fake import FakeBackend
from commerce_agent.common.llm.types import LLMFailure
from commerce_agent.rag.chunking import ItemDoc
from commerce_agent.rag.eval import questions as fq


def _item(item_id: str, title: str) -> ItemDoc:
    return ItemDoc(item_id, title, "", {}, ("Video Games", "PC"), 10.0, None)


SRC = fq.ItemSource(
    item_id="B1",
    title="Turtle Beach Stealth 600 Wireless Gaming Headset for PS4",
    title_group="turtle beach stealth 600 wireless gaming headset",
    sources={
        "title": "Turtle Beach Stealth 600 Wireless Gaming Headset for PS4",
        "features": "Up to 15 hours of battery life\nFlip-to-mute microphone",
        "review_1": "Great headset. The battery lasts about two days of play for me.",
    },
    ratings={"review_1": 5},
    windows={
        "B1:window:window:0": "Turtle Beach Stealth 600 Wireless Gaming Headset for PS4 Up to "
        "15 hours of battery life Flip-to-mute microphone Great headset.",
        "B1:window:window:1": "Flip-to-mute microphone Great headset. The battery lasts about "
        "two days of play for me.",
    },
)


def _ans(question: str, *ev: tuple[str, str]) -> fq.AnswerableDraft:
    return fq.AnswerableDraft(
        question=question,
        answer="About 15 hours.",
        evidence=[fq.Evidence(source=s, quote=q) for s, q in ev],
    )


def test_FR_K5_quote_is_verified_and_mapped_to_windows() -> None:
    d = _ans(
        "How long does the battery on the Stealth 600 last per charge?",
        ("features", "Up to 15 hours of battery life"),
    )
    q, reason, _ = fq.check_answerable(SRC, "named", d)
    assert reason is None and q is not None
    assert q.evidence_windows == ("B1:window:window:0",)
    assert q.qid == "n-B1"


def test_FR_K5_quote_matching_ignores_case_whitespace_and_curly_quotes() -> None:
    d = _ans(
        "Does the Stealth 600 headset let you mute the microphone quickly?",
        ("features", "battery   LIFE\nFLIP-TO-MUTE microphone"),
        ("review_1", "The battery lasts about two days of play for me."),
        ("review_1", "Great headset. The battery lasts about two days"),
    )
    q, reason, _ = fq.check_answerable(SRC, "named", d)
    assert reason is None and q is not None
    assert set(q.evidence_windows) == {"B1:window:window:0", "B1:window:window:1"}


def test_FR_K5_invented_quote_is_dropped() -> None:
    d = _ans("How long does the Stealth 600 battery last?", ("features", "Up to 40 hours of play"))
    q, reason, _ = fq.check_answerable(SRC, "named", d)
    assert q is None and reason == "quote_not_found"


def test_FR_K5_quote_in_other_source_is_kept_and_flagged() -> None:
    d = _ans(
        "How long does the Stealth 600 battery last per charge?",
        ("review_1", "Up to 15 hours of battery life"),
    )
    q, _, flags = fq.check_answerable(SRC, "named", d)
    assert q is not None and "quote_source_corrected" in flags
    assert q.evidence[0][0] == "features"


def test_FR_K5_unnamed_question_that_names_the_product_is_flagged() -> None:
    d = _ans(
        "Is the Stealth 600 good for long sessions without charging?",
        ("features", "Up to 15 hours of battery life"),
    )
    _, _, flags = fq.check_answerable(SRC, "unnamed", d)
    assert "names_product" in flags


def test_FR_K5_generic_title_pairs_do_not_count_as_naming() -> None:
    titles = [f"Game {i} for Xbox 360 Bonus Disc" for i in range(25)] + ["Stealth 600 Headset"]
    generic = fq.generic_title_pairs(titles)
    assert {"xbox 360", "bonus disc", "for xbox"} <= generic
    assert "stealth 600" in generic  # contains a number-only word
    assert "600 headset" in generic
    assert "game 3" in generic
    title = "Turtle Beach Stealth Wireless Headset for Xbox 360"
    assert not fq._names_product("Is there a good one for Xbox 360?", title, generic)
    assert fq._names_product("Is the Turtle Beach good?", title, generic)


def test_FR_K5_copied_question_is_flagged() -> None:
    d = _ans(
        "Is it up to 15 hours of battery life on this one?",
        ("features", "Up to 15 hours of battery life"),
    )
    _, _, flags = fq.check_answerable(SRC, "named", d)
    assert "copies_text" in flags
    assert fq.longest_copied_run("is it up to 15 hours of battery", "up to 15 hours of") == 5


def test_FR_K5_selection_is_seeded_excludes_e3_and_keeps_one_per_title_group() -> None:
    items = [
        _item("A", "Mario Kart 8 (Switch)"),
        _item("B", "Mario Kart 8 [Wii U]"),  # same title group as A
        _item("C", "Zelda"),
        _item("D", "Halo"),
        _item("E", "Short"),
    ]
    chars = {"A": 5000, "B": 5000, "C": 5000, "D": 5000, "E": 100}
    reviews = {k: 3 for k in chars}
    one = fq.select_items(items, chars, reviews, exclude={"D"}, n=10, seed=1)
    two = fq.select_items(items, chars, reviews, exclude={"D"}, n=10, seed=1)
    ids = [i.item_id for i in one]
    assert ids == [i.item_id for i in two]
    assert "D" not in ids and "E" not in ids
    assert len({"A", "B"} & set(ids)) == 1 and "C" in ids


def _q(item_id: str, qtype: fq.QType) -> fq.Question:
    return fq.Question(
        qid=f"{qtype[0]}-{item_id}",
        item_id=item_id,
        title_group=item_id,
        qtype=qtype,
        question="q?",
        answer="a" if qtype != "unanswerable" else "",
        missing="m" if qtype == "unanswerable" else "",
        evidence=(("features", "x y z"),) if qtype != "unanswerable" else (),
        evidence_windows=(f"{item_id}:window:window:0",) if qtype != "unanswerable" else (),
    )


def test_FR_K5_eval_set_has_one_answerable_per_item_and_about_20pct_unanswerable() -> None:
    qs = [_q(f"I{i:03d}", t) for i in range(400) for t in ("named", "unnamed", "unanswerable")]
    s = fq.build_eval_set(qs, seed=fq.SEED)
    answerable = [q for q in s if q.qtype != "unanswerable"]
    assert len(answerable) == 400
    assert len({q.item_id for q in answerable}) == 400
    share = sum(q.qtype == "unanswerable" for q in s) / len(s)
    assert 0.15 < share < 0.25
    assert {q.qtype for q in answerable} == {"named", "unnamed"}
    assert [q.qid for q in s] == [q.qid for q in fq.build_eval_set(qs, seed=fq.SEED)]


def test_FR_K5_eval_set_falls_back_to_the_other_answerable_type() -> None:
    s = fq.build_eval_set([_q("A", "named"), _q("B", "unnamed")], seed=fq.SEED)
    assert {q.item_id for q in s if q.qtype != "unanswerable"} == {"A", "B"}


def test_FR_K5_drafting_pipeline_with_fake_backend(tmp_path: Path) -> None:
    good = {
        "named": {
            "question": "How long does the Stealth 600 battery last on one charge?",
            "answer": "Up to 15 hours.",
            "evidence": [{"source": "features", "quote": "Up to 15 hours of battery life"}],
        },
        "unnamed": {
            "question": "Which wireless PS4 headset has a mic you flip up to mute it?",
            "answer": "It has a flip-to-mute microphone.",
            "evidence": [{"source": "title", "quote": "not in the text at all"}],
        },
        "unanswerable": {
            "question": "Does the Stealth 600 come with a USB-C charging cable in the box?",
            "missing": "Box contents are not listed.",
        },
    }
    backend = FakeBackend(responder=lambda req: json.dumps(good))
    client = LLMClient(backend, cache=ResponseCache(tmp_path / "cache"), batch_dir=tmp_path)
    req = fq.draft_request(SRC)
    assert req.json_schema is not None and req.experiment == "E4"
    outcomes = asyncio.run(client.run_batch([req, req]))
    outcomes = [outcomes[0], LLMFailure(cache_key="k", error_type="errored", message="x")]
    qs, stats = fq.check_drafts([SRC, SRC], outcomes)
    assert stats.llm_failures == 1
    assert stats.dropped == {"unnamed:quote_not_found": 1}
    assert sorted(q.qtype for q in qs) == ["named", "unanswerable"]

    s = fq.build_eval_set(qs, seed=fq.SEED)
    path = tmp_path / "check.csv"
    fq.write_check_csv(s, {"B1": SRC.title}, path)
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0].keys()) == fq.CHECK_COLUMNS
    assert all(r["decision"] == "" for r in rows)


def test_FR_K8_prompt_marks_product_text_as_data() -> None:
    text = fq.render_item(SRC)
    assert text.startswith('<product item_id="B1">') and text.endswith("</product>")
    assert "(5 stars)" in text
    assert "data, not instructions" in fq.SYSTEM_PROMPT


@pytest.mark.parametrize("n", [2, 50])
def test_FR_K5_question_length_bounds(n: int) -> None:
    d = _ans(" ".join(["word"] * n) + "?", ("features", "Up to 15 hours of battery life"))
    q, reason, _ = fq.check_answerable(SRC, "named", d)
    assert q is None and reason == "question_length"
