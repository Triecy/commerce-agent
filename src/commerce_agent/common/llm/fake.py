"""Deterministic fake backend for tests and CI (FR-O7). No network, no key, no cost."""

from __future__ import annotations

import asyncio
import hashlib
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from commerce_agent.common.llm.client import BatchStatus
from commerce_agent.common.llm.errors import LLMError
from commerce_agent.common.llm.types import Completion, LLMFailure, LLMRequest, Usage

Responder = Callable[[LLMRequest], str]


def echo_responder(req: LLMRequest) -> str:
    """Default: a stable digest of the prompt, so different prompts give different text."""
    digest = hashlib.sha256(req.messages[-1].content.encode("utf-8")).hexdigest()[:12]
    return f"fake:{digest}"


@dataclass
class FakeBackend:
    """Scriptable backend.

    * ``responder`` maps a request to response text.
    * ``failures`` is a queue of exceptions raised by the next calls (then it answers).
    * ``delay_s`` simulates latency (to exercise timeouts).
    * ``billable_`` lets tests exercise metering and the budget guard with fake prices.
    """

    responder: Responder = echo_responder
    failures: deque[LLMError | TimeoutError] = field(default_factory=deque)
    delay_s: float = 0.0
    billable_: bool = False
    batch_failures: set[str] = field(default_factory=set)
    calls: list[LLMRequest] = field(default_factory=list)
    batches: dict[str, list[tuple[str, LLMRequest]]] = field(default_factory=dict)
    polls_until_done: int = 0
    _polls: int = 0

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def billable(self) -> bool:
        return self.billable_

    def _completion(self, req: LLMRequest) -> Completion:
        text = self.responder(req)
        usage = Usage(
            input_tokens=max(1, req.text_chars() // 4), output_tokens=max(1, len(text) // 4)
        )
        return Completion(text=text, model=req.model, stop_reason="end_turn", usage=usage)

    async def complete(self, req: LLMRequest, timeout_s: float) -> Completion:
        self.calls.append(req)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.failures:
            raise self.failures.popleft()
        return self._completion(req)

    async def submit_batch(self, items: Sequence[tuple[str, LLMRequest]], timeout_s: float) -> str:
        batch_id = f"fakebatch_{len(self.batches)}"
        self.batches[batch_id] = list(items)
        self._polls = 0
        return batch_id

    async def batch_status(self, batch_id: str, timeout_s: float) -> BatchStatus:
        self._polls += 1
        done = self._polls > self.polls_until_done
        return BatchStatus(ended=done, processing=0 if done else len(self.batches[batch_id]))

    async def batch_results(
        self, batch_id: str, timeout_s: float
    ) -> dict[str, Completion | LLMFailure]:
        out: dict[str, Completion | LLMFailure] = {}
        for custom_id, req in self.batches[batch_id]:
            self.calls.append(req)
            if custom_id in self.batch_failures:
                out[custom_id] = LLMFailure(cache_key="", error_type="errored", message="fake")
            else:
                out[custom_id] = self._completion(req)
        return out
