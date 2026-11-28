"""FR-O7: the Claude backend against a mocked HTTP transport (no network, fake key)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from commerce_agent.common.llm.budget import BudgetGuard, SpendLedger
from commerce_agent.common.llm.cache import ResponseCache
from commerce_agent.common.llm.claude import ClaudeBackend, request_params
from commerce_agent.common.llm.client import LLMClient
from commerce_agent.common.llm.errors import LLMPermanentError, LLMTransientError
from commerce_agent.common.llm.types import OPUS, SONNET, LLMRequest, user
from commerce_agent.common.resilience.retry import RetryPolicy


def _message(text: str = "hi") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": SONNET,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 50,
        },
    }


def _backend(handler: Any) -> ClaudeBackend:
    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    return ClaudeBackend("test-key-not-real", http_client=http)


def test_FR_O7_claude_request_shape_has_no_sampling_params() -> None:
    req = LLMRequest(
        model=OPUS,
        system="rules",
        messages=user("q"),
        max_tokens=50,
        effort="low",
        json_schema={"type": "object"},
        cache_system=True,
    )
    params = request_params(req)
    assert "temperature" not in params and "top_p" not in params
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert params["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }


def test_FR_O7_claude_complete_maps_usage_and_meters(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=_message("answer"))

    client = LLMClient(
        _backend(handler),
        cache=ResponseCache(tmp_path / "c"),
        guard=BudgetGuard(SpendLedger(tmp_path / "l.jsonl")),
    )
    resp = asyncio.run(client.complete(LLMRequest(model=SONNET, messages=user("q"), max_tokens=10)))
    assert resp.text == "answer"
    assert resp.usage.cache_read_tokens == 50
    # 100 * 2 + 20 * 10 + 50 * 0.10 per MTok
    assert resp.cost_usd == pytest.approx((100 * 2 + 20 * 10 + 50 * 0.10) / 1e6)
    assert seen[0]["model"] == SONNET and "temperature" not in seen[0]


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, LLMTransientError), (529, LLMTransientError), (400, LLMPermanentError)],
)
def test_FR_O7_claude_errors_are_classified(status: int, expected: type[Exception]) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status, json={"type": "error", "error": {"type": "x", "message": "boom"}}
        )

    backend = _backend(handler)
    req = LLMRequest(model=SONNET, messages=user("q"), max_tokens=10)
    with pytest.raises(expected):
        asyncio.run(backend.complete(req, timeout_s=5))


def test_FR_O7_claude_sdk_retries_are_disabled(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(
            429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
        )

    client = LLMClient(
        _backend(handler),
        cache=ResponseCache(tmp_path / "c"),
        guard=BudgetGuard(SpendLedger(tmp_path / "l.jsonl")),
        retry=RetryPolicy(max_attempts=2, base_delay_s=0, max_delay_s=0),
    )
    with pytest.raises(LLMTransientError):
        asyncio.run(client.complete(LLMRequest(model=SONNET, messages=user("q"), max_tokens=5)))
    assert calls == 2  # our policy's attempts only; no hidden SDK retries


def test_FR_O7_claude_batch_roundtrip(tmp_path: Path) -> None:
    """submit -> poll -> results through the SDK's batch endpoints (mocked)."""
    submitted: list[dict[str, Any]] = []
    polls = 0

    def batch_obj(status: str) -> dict[str, Any]:
        return {
            "id": "msgbatch_1",
            "type": "message_batch",
            "processing_status": status,
            "request_counts": {
                "processing": 0 if status == "ended" else 2,
                "succeeded": 1 if status == "ended" else 0,
                "errored": 1 if status == "ended" else 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": "2026-11-26T00:00:00Z",
            "expires_at": "2026-11-27T00:00:00Z",
            "ended_at": None,
            "cancel_initiated_at": None,
            "archived_at": None,
            "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"
            if status == "ended"
            else None,
        }

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal polls
        path = request.url.path
        if request.method == "POST" and path.endswith("/messages/batches"):
            submitted.extend(json.loads(request.content)["requests"])
            return httpx2.Response(200, json=batch_obj("in_progress"))
        if path.endswith("/results"):
            ok, bad = submitted[0]["custom_id"], submitted[1]["custom_id"]
            lines = [
                {"custom_id": ok, "result": {"type": "succeeded", "message": _message("A")}},
                {
                    "custom_id": bad,
                    "result": {
                        "type": "errored",
                        "error": {
                            "type": "error",
                            "error": {"type": "invalid_request_error", "message": "nope"},
                        },
                    },
                },
            ]
            return httpx2.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())
        polls += 1
        return httpx2.Response(200, json=batch_obj("ended" if polls >= 2 else "in_progress"))

    ledger = SpendLedger(tmp_path / "l.jsonl")
    client = LLMClient(
        _backend(handler),
        cache=ResponseCache(tmp_path / "c"),
        guard=BudgetGuard(ledger),
    )
    reqs = [
        LLMRequest(model=SONNET, messages=user(t), max_tokens=10, experiment="E4")
        for t in ("good", "bad")
    ]
    out = asyncio.run(client.run_batch(reqs, poll_interval_s=0.0))
    assert out[0].text == "A" and out[0].batch  # type: ignore[union-attr]
    assert out[1].error_type == "errored" and "nope" in out[1].message  # type: ignore[union-attr]
    assert all("temperature" not in r["params"] for r in submitted)
    (record,) = ledger.records()
    assert record["batch"] is True
    assert record["cost_usd"] == pytest.approx((100 * 2 + 20 * 10 + 50 * 0.10) / 1e6 / 2)
    assert not list((tmp_path / "c" / "batches").glob("*.json"))  # pending file cleared
