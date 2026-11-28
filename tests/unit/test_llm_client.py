"""FR-O7 / NFR-4: LLMClient with the Fake backend (offline, no key, no cost)."""

from __future__ import annotations

import ast
import asyncio
import json
from collections import deque
from pathlib import Path

import pytest
from pydantic import BaseModel

from commerce_agent.common.config import Settings
from commerce_agent.common.llm import pricing
from commerce_agent.common.llm.budget import BudgetGuard, SpendLedger
from commerce_agent.common.llm.cache import ResponseCache, cache_key
from commerce_agent.common.llm.client import LLMClient, parse_structured, strict_json_schema
from commerce_agent.common.llm.errors import (
    BudgetExceededError,
    LLMConfigError,
    LLMPermanentError,
    LLMTransientError,
    StructuredOutputError,
)
from commerce_agent.common.llm.factory import make_llm_client
from commerce_agent.common.llm.fake import FakeBackend
from commerce_agent.common.llm.ollama import OllamaBackend
from commerce_agent.common.llm.types import HAIKU, OPUS, SONNET, LLMFailure, LLMRequest, user
from commerce_agent.common.resilience.breaker import CircuitBreaker, CircuitOpenError
from commerce_agent.common.resilience.deadline import Deadline, DeadlineExceeded
from commerce_agent.common.resilience.retry import RetryPolicy

SRC = Path(__file__).resolve().parents[2] / "src" / "commerce_agent"
FAST = RetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.0)


def req(text: str = "hello", *, model: str = SONNET, experiment: str = "E4", **kw: object):
    return LLMRequest(model=model, messages=user(text), max_tokens=200, experiment=experiment, **kw)


def client(
    tmp_path: Path, backend: FakeBackend | None = None, *, guard: bool = True, **kw: object
) -> LLMClient:
    backend = backend or FakeBackend()
    return LLMClient(
        backend,
        cache=ResponseCache(tmp_path / "cache"),
        guard=BudgetGuard(SpendLedger(tmp_path / "ledger.jsonl")) if guard else None,
        **({"retry": FAST} | kw),  # type: ignore[arg-type]
    )


def run[T](coro: object) -> T:
    return asyncio.run(coro)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- cache


def test_FR_O7_rerun_hits_cache_with_zero_real_calls(tmp_path: Path) -> None:
    backend = FakeBackend()
    first = client(tmp_path, backend)
    r1 = run(first.complete(req("q1")))
    assert not r1.cached and len(backend.calls) == 1

    second = client(tmp_path, backend)  # a new run, same cache directory
    r2 = run(second.complete(req("q1")))
    assert r2.cached and r2.text == r1.text
    assert len(backend.calls) == 1
    assert second.stats.real_calls == 0 and second.stats.cache_hits == 1


def test_FR_O7_cache_key_ignores_accounting_fields_only() -> None:
    base = req("q", purpose="answer", experiment="E4")
    assert cache_key(base, "claude") == cache_key(
        req("q", purpose="judge", experiment="dev"), "claude"
    )
    assert cache_key(base, "claude") != cache_key(base, "fake")
    assert cache_key(base, "claude") != cache_key(req("q", model=OPUS), "claude")
    assert cache_key(base, "claude") != cache_key(req("q", effort="low"), "claude")


# --------------------------------------------------------------------------- interchangeable


class Answer(BaseModel):
    answer: str
    abstained: bool


def test_FR_O7_backends_are_interchangeable(tmp_path: Path) -> None:
    """Same client code, same response type, whichever backend is plugged in."""
    import httpx

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is False
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": '{"answer": "x", "abstained": false}'},
                "prompt_eval_count": 5,
                "eval_count": 3,
            },
        )

    backends = [
        FakeBackend(responder=lambda r: '{"answer": "x", "abstained": false}'),
        OllamaBackend(transport=httpx.MockTransport(ollama_handler)),
    ]
    for i, backend in enumerate(backends):
        c = LLMClient(backend, cache=ResponseCache(tmp_path / f"c{i}"), retry=FAST)
        parsed, resp = run(c.complete_structured(req("q"), Answer))
        assert parsed == Answer(answer="x", abstained=False)
        assert resp.cost_usd == 0.0 and not resp.cached


def test_FR_O7_structured_output_validation() -> None:
    assert parse_structured('Sure:\n```json\n{"answer": "a", "abstained": true}\n```', Answer)
    with pytest.raises(StructuredOutputError):
        parse_structured('{"answer": 3}', Answer)
    schema = strict_json_schema(Answer)
    assert schema["additionalProperties"] is False


# --------------------------------------------------------------------------- timeouts, retries


def test_FR_O7_timeout_is_enforced(tmp_path: Path) -> None:
    backend = FakeBackend(delay_s=0.5)
    c = client(tmp_path, backend, timeout_s=0.05, retry=RetryPolicy(max_attempts=1))
    with pytest.raises(TimeoutError):
        run(c.complete(req()))


def test_FR_O7_deadline_caps_the_timeout(tmp_path: Path) -> None:
    c = client(tmp_path, FakeBackend(), timeout_s=60)
    expired = Deadline(at=0.0, clock=lambda: 1.0)
    with pytest.raises(DeadlineExceeded):
        run(c.complete(req(), deadline=expired))


def test_FR_O7_transient_errors_are_retried(tmp_path: Path) -> None:
    backend = FakeBackend(failures=deque([LLMTransientError("429"), LLMTransientError("529")]))
    c = client(tmp_path, backend)
    resp = run(c.complete(req()))
    assert resp.text.startswith("fake:")
    assert c.stats.retry.retries == 2 and len(backend.calls) == 3


def test_FR_O7_permanent_errors_are_not_retried(tmp_path: Path) -> None:
    backend = FakeBackend(failures=deque([LLMPermanentError("400")]))
    c = client(tmp_path, backend)
    with pytest.raises(LLMPermanentError):
        run(c.complete(req()))
    assert len(backend.calls) == 1 and c.stats.failures == 1


def test_FR_O7_circuit_breaker_fails_fast(tmp_path: Path) -> None:
    backend = FakeBackend(failures=deque([LLMTransientError("down")] * 10))
    breaker = CircuitBreaker(name="t", failure_threshold=2, reset_timeout_s=60)
    c = client(tmp_path, backend, breaker=breaker, retry=RetryPolicy(max_attempts=1))
    for _ in range(2):
        with pytest.raises(LLMTransientError):
            run(c.complete(req(f"q{_}")))
    with pytest.raises(CircuitOpenError):
        run(c.complete(req("q-next")))
    assert len(backend.calls) == 2


# --------------------------------------------------------------------------- metering, budget


def test_FR_O7_metering_writes_ledger_without_text(tmp_path: Path) -> None:
    backend = FakeBackend(billable_=True, responder=lambda r: "secret answer text")
    c = client(tmp_path, backend)
    resp = run(c.complete(req("a prompt with review text", purpose="answer")))
    expected = pricing.cost_usd(SONNET, resp.usage, batch=False)
    assert resp.cost_usd == pytest.approx(expected) and expected > 0
    raw = (tmp_path / "ledger.jsonl").read_text()
    record = json.loads(raw)
    assert record["experiment"] == "E4" and record["purpose"] == "answer"
    assert "review text" not in raw and "secret" not in raw
    assert c.stats.cost_usd == pytest.approx(expected)


def test_NFR_4_preflight_refuses_over_cap(tmp_path: Path) -> None:
    c = client(tmp_path, FakeBackend(billable_=True))
    big = [
        LLMRequest(model=OPUS, messages=user(f"q{i}"), max_tokens=100_000, experiment="FR-O6")
        for i in range(2)
    ]  # 2 x 100k Opus output tokens = USD 4 > FR-O6 cap of USD 2
    with pytest.raises(BudgetExceededError, match="FR-O6"):
        c.preflight(big, batch=False)


def test_NFR_4_preflight_counts_only_uncached(tmp_path: Path) -> None:
    c = client(tmp_path, FakeBackend(billable_=True))
    run(c.complete(req("seen")))
    est = c.estimate([req("seen"), req("new"), req("new")], batch=True)
    assert (est.requests, est.uncached) == (3, 1)
    assert est.usd == pytest.approx(pricing.estimate_cost(req("new"), batch=True))


def test_NFR_4_refuses_when_total_is_spent(tmp_path: Path) -> None:
    ledger = SpendLedger(tmp_path / "ledger.jsonl")
    ledger.path.write_text(
        json.dumps({"experiment": "E5", "cost_usd": 50.0})
        + "\n"
        + json.dumps({"experiment": "E4", "cost_usd": 48.0})
        + "\n"
    )
    guard = BudgetGuard(ledger)
    with pytest.raises(BudgetExceededError, match="cap"):
        guard.ensure_open("E4")
    guard.authorize("dev", 7.9)
    with pytest.raises(BudgetExceededError, match="total"):
        BudgetGuard(ledger, total=100.0).authorize("dev", 2.5)
    with pytest.raises(BudgetExceededError, match="no cap"):
        guard.authorize("E9", 0.01)


def test_NFR_4_billable_backend_requires_guard(tmp_path: Path) -> None:
    with pytest.raises(LLMConfigError):
        client(tmp_path, FakeBackend(billable_=True), guard=False)


def test_NFR_4_prices_match_adr_0006() -> None:
    assert pricing.PRICES[SONNET].input == 2.0 and pricing.PRICES[SONNET].output == 10.0
    assert pricing.PRICES[OPUS].input == 4.0 and pricing.PRICES[OPUS].output == 20.0
    assert pricing.PRICES[HAIKU].input == 0.10 and pricing.PRICES[HAIKU].output == 0.50
    one_m = pricing.Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert pricing.cost_usd(OPUS, one_m, batch=True) == pytest.approx(12.0)


# --------------------------------------------------------------------------- batch


def test_FR_O7_batch_skips_cached_and_keeps_order(tmp_path: Path) -> None:
    backend = FakeBackend(billable_=True, polls_until_done=2)
    c = client(tmp_path, backend)
    run(c.complete(req("cached")))
    reqs = [req("a"), req("cached"), req("b"), req("a")]
    out = run(c.run_batch(reqs, poll_interval_s=0.0))
    assert [type(o).__name__ for o in out] == ["LLMResponse"] * 4
    assert len(backend.batches) == 1
    submitted = next(iter(backend.batches.values()))
    assert sorted(r.messages[0].content for _, r in submitted) == ["a", "b"]  # deduped
    assert out[0].text == out[3].text  # type: ignore[union-attr]
    records = SpendLedger(tmp_path / "ledger.jsonl").records()
    assert sum(r["batch"] for r in records) == 2
    # batch price is half the interactive price
    resp_b = out[2]
    assert resp_b.batch  # type: ignore[union-attr]
    # a re-run is served entirely from the cache: no new batch
    out2 = run(client(tmp_path, backend).run_batch(reqs, poll_interval_s=0.0))
    assert len(backend.batches) == 1 and all(o.cached for o in out2)  # type: ignore[union-attr]


def test_FR_O7_batch_reports_failed_items(tmp_path: Path) -> None:
    backend = FakeBackend(batch_failures={"r000001"})
    c = client(tmp_path, backend)
    out = run(c.run_batch([req("ok"), req("bad")], poll_interval_s=0.0))
    assert not isinstance(out[0], LLMFailure)
    assert isinstance(out[1], LLMFailure) and out[1].error_type == "errored"
    assert c.stats.failures == 1


def test_FR_O7_batch_preflight_refuses_before_submitting(tmp_path: Path) -> None:
    backend = FakeBackend(billable_=True)
    c = client(tmp_path, backend)
    big = [
        LLMRequest(model=OPUS, messages=user(f"q{i}"), max_tokens=128_000, experiment="FR-M")
        for i in range(4)
    ]
    with pytest.raises(BudgetExceededError):
        run(c.run_batch(big, poll_interval_s=0.0))
    assert backend.batches == {}


def test_FR_O7_batch_without_batch_endpoint_falls_back(tmp_path: Path) -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "ok"}, "model": "m"})

    c = LLMClient(
        OllamaBackend(transport=httpx.MockTransport(handler)),
        cache=ResponseCache(tmp_path / "c"),
        retry=FAST,
    )
    out = run(c.run_batch([req("x"), req("y")]))
    assert [o.text for o in out] == ["ok", "ok"]  # type: ignore[union-attr]


# --------------------------------------------------------------------------- wiring


def test_FR_O7_factory_defaults_to_fake(tmp_path: Path) -> None:
    c = make_llm_client(Settings())
    assert c.provider == "fake" and not c.backend.billable


def test_FR_O7_claude_needs_key_from_environment() -> None:
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        make_llm_client(Settings(llm_provider="claude"))


def test_FR_O7_no_vendor_sdk_imports_outside_llm_client() -> None:
    allowed = SRC / "common" / "llm" / "claude.py"
    offenders = []
    for path in SRC.rglob("*.py"):
        if path == allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(
                n.split(".")[0] in {"anthropic", "langchain_anthropic", "openai"} for n in names
            ):
                offenders.append(str(path.relative_to(SRC)))
    assert offenders == []


def test_NFR_4_spend_report_lists_caps(tmp_path: Path) -> None:
    from commerce_agent.common.llm.spend import render

    ledger = SpendLedger(tmp_path / "l.jsonl")
    ledger.path.write_text(json.dumps({"experiment": "E4", "cost_usd": 1.25}) + "\n")
    out = render(ledger)
    assert "E4" in out and "46.75" in out and "left 108.75" in out
