"""``LLMClient``: the only way business code talks to an LLM (FR-O7, ADR-0006).

Responsibilities, in call order for :meth:`LLMClient.complete`:

1. **Cache** lookup by request hash. A hit returns immediately and costs nothing.
2. **Budget** check (billable backends only): refuse once the experiment cap or the
   total is reached (NFR-4). Whole runs are authorized up front with :meth:`preflight`.
3. **Circuit breaker**: fail fast while the provider is considered down.
4. **Enforced timeout**: ``min(client timeout, request deadline)`` wraps the backend call
   (``asyncio.timeout``) and is passed down so the HTTP request is cancelled too.
5. **Retry** with backoff, jitter and a retry budget, for transient errors only.
   A completion has no side effects, so repeating it is safe (it only costs money,
   which step 2 bounds).
6. **Metering**: token usage -> cost (``pricing``), appended to the spend ledger.

:meth:`LLMClient.run_batch` does the same for non-interactive jobs through the provider's
Batch API (50% price). Pending batch IDs are saved to disk so a crashed run can resume
instead of paying twice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from commerce_agent.common.llm import pricing
from commerce_agent.common.llm.budget import BudgetGuard, SpendRecord
from commerce_agent.common.llm.cache import ResponseCache, cache_key
from commerce_agent.common.llm.errors import (
    LLMConfigError,
    LLMPermanentError,
    LLMTransientError,
    StructuredOutputError,
)
from commerce_agent.common.llm.types import (
    Completion,
    LLMFailure,
    LLMRequest,
    LLMResponse,
)
from commerce_agent.common.resilience.breaker import CircuitBreaker
from commerce_agent.common.resilience.deadline import Deadline, effective_timeout
from commerce_agent.common.resilience.retry import (
    RetryBudget,
    RetryPolicy,
    RetryStats,
    retry_async,
)

logger = logging.getLogger(__name__)


class LLMBackend(Protocol):
    """One provider. ``complete`` must honor ``timeout_s`` and raise only ``LLMError``s."""

    @property
    def provider(self) -> str: ...

    @property
    def billable(self) -> bool: ...

    async def complete(self, req: LLMRequest, timeout_s: float) -> Completion: ...


@dataclass(frozen=True, slots=True)
class BatchStatus:
    ended: bool
    processing: int = 0
    succeeded: int = 0
    errored: int = 0


@runtime_checkable
class BatchBackend(Protocol):
    """A provider with an asynchronous batch endpoint."""

    async def submit_batch(
        self, items: Sequence[tuple[str, LLMRequest]], timeout_s: float
    ) -> str: ...

    async def batch_status(self, batch_id: str, timeout_s: float) -> BatchStatus: ...

    async def batch_results(
        self, batch_id: str, timeout_s: float
    ) -> dict[str, Completion | LLMFailure]: ...


@dataclass(slots=True)
class RunStats:
    """Counters for one client instance (one evaluation run)."""

    calls: int = 0
    cache_hits: int = 0
    real_calls: int = 0
    batch_calls: int = 0
    failures: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    retry: RetryStats = field(default_factory=RetryStats)

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "real_calls": self.real_calls,
            "batch_calls": self.batch_calls,
            "failures": self.failures,
            "cost_usd": round(self.cost_usd, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "retries": self.retry.retries,
        }


@dataclass(frozen=True, slots=True)
class Estimate:
    experiment: str
    requests: int
    uncached: int
    usd: float
    batch: bool


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, LLMTransientError | TimeoutError)


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_structured[T: BaseModel](text: str, schema: type[T]) -> T:
    """Validate ``text`` (pure JSON, or JSON wrapped in prose / a code fence)."""
    candidates = [text.strip()]
    match = _JSON_BLOCK.search(text)
    if match:
        candidates.append(match.group(0))
    last: Exception | None = None
    for candidate in candidates:
        try:
            return schema.model_validate_json(candidate)
        except ValidationError as exc:
            last = exc
    raise StructuredOutputError(f"response does not match {schema.__name__}: {last}")


def strict_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema with ``additionalProperties: false`` on every object."""

    def close(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for value in node:
                close(value)

    out = schema.model_json_schema()
    close(out)
    return out


class LLMClient:
    def __init__(
        self,
        backend: LLMBackend,
        *,
        cache: ResponseCache | None = None,
        guard: BudgetGuard | None = None,
        timeout_s: float = 60.0,
        retry: RetryPolicy | None = None,
        retry_budget: RetryBudget | None = None,
        breaker: CircuitBreaker | None = None,
        run_id: str | None = None,
        batch_dir: Path | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if backend.billable and guard is None:
            raise LLMConfigError("a billable backend needs a BudgetGuard (NFR-4)")
        self.backend = backend
        self.cache = cache
        self.guard = guard
        self.timeout_s = timeout_s
        self.retry = retry or RetryPolicy()
        self.retry_budget = retry_budget or RetryBudget()
        self.breaker = breaker or CircuitBreaker(name=f"llm:{backend.provider}")
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.batch_dir = batch_dir or (
            cache.root / "batches" if cache is not None else Path("data/cache/llm/batches")
        )
        self.stats = RunStats()
        self._rng = rng or random.Random()  # noqa: S311 - jitter only

    # ------------------------------------------------------------------ helpers

    @property
    def provider(self) -> str:
        return self.backend.provider

    def key(self, req: LLMRequest) -> str:
        return cache_key(req, self.backend.provider)

    def _cached(self, key: str) -> Completion | None:
        return self.cache.get(key) if self.cache is not None else None

    def _cost(self, req: LLMRequest, completion: Completion, *, batch: bool) -> float:
        if not self.backend.billable:
            return 0.0
        return pricing.cost_usd(req.model, completion.usage, batch=batch)

    def _record(
        self, req: LLMRequest, key: str, completion: Completion, *, batch: bool, latency_ms: float
    ) -> LLMResponse:
        cost = self._cost(req, completion, batch=batch)
        if self.cache is not None:
            self.cache.put(key, req, completion, batch=batch)
        if self.backend.billable and self.guard is not None:
            u = completion.usage
            self.guard.charge(
                SpendRecord(
                    run_id=self.run_id,
                    experiment=req.experiment,
                    purpose=req.purpose,
                    model=req.model,
                    batch=batch,
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    cache_write_tokens=u.cache_write_tokens,
                    cache_read_tokens=u.cache_read_tokens,
                    cost_usd=cost,
                    cache_key=key,
                )
            )
        self.stats.real_calls += 1
        self.stats.batch_calls += int(batch)
        self.stats.cost_usd += cost
        self.stats.input_tokens += completion.usage.input_tokens
        self.stats.output_tokens += completion.usage.output_tokens
        return self._response(completion, key, cost=cost, cached=False, batch=batch, ms=latency_ms)

    @staticmethod
    def _response(
        c: Completion, key: str, *, cost: float, cached: bool, batch: bool, ms: float
    ) -> LLMResponse:
        return LLMResponse(
            text=c.text,
            model=c.model,
            stop_reason=c.stop_reason,
            usage=c.usage,
            cost_usd=cost,
            cached=cached,
            batch=batch,
            latency_ms=ms,
            cache_key=key,
        )

    # ------------------------------------------------------------------ budget

    def estimate(self, reqs: Sequence[LLMRequest], *, batch: bool) -> Estimate:
        """Worst-case cost of the requests that are not cached yet."""
        experiments = {r.experiment for r in reqs}
        if len(experiments) > 1:
            raise LLMConfigError(f"one run = one experiment; got {sorted(experiments)}")
        seen: set[str] = set()
        usd = 0.0
        uncached = 0
        for req in reqs:
            key = self.key(req)
            if key in seen or (self.cache is not None and key in self.cache):
                continue
            seen.add(key)
            uncached += 1
            if self.backend.billable:
                usd += pricing.estimate_cost(req, batch=batch)
        return Estimate(
            experiment=next(iter(experiments), "dev"),
            requests=len(reqs),
            uncached=uncached,
            usd=usd,
            batch=batch,
        )

    def preflight(self, reqs: Sequence[LLMRequest], *, batch: bool) -> Estimate:
        """Estimate a whole run and refuse it if it does not fit the budget (NFR-4)."""
        est = self.estimate(reqs, batch=batch)
        if self.backend.billable and self.guard is not None and est.uncached:
            self.guard.authorize(est.experiment, est.usd)
        logger.info(
            "llm preflight",
            extra={
                "experiment": est.experiment,
                "requests": est.requests,
                "uncached": est.uncached,
                "estimate_usd": round(est.usd, 4),
                "batch": batch,
            },
        )
        return est

    # ------------------------------------------------------------------ interactive

    async def complete(self, req: LLMRequest, *, deadline: Deadline | None = None) -> LLMResponse:
        self.stats.calls += 1
        key = self.key(req)
        hit = self._cached(key)
        if hit is not None:
            self.stats.cache_hits += 1
            return self._response(hit, key, cost=0.0, cached=True, batch=False, ms=0.0)
        if self.backend.billable and self.guard is not None:
            self.guard.ensure_open(req.experiment)

        async def attempt() -> Completion:
            self.breaker.before_call()
            timeout = effective_timeout(self.timeout_s, deadline)
            try:
                async with asyncio.timeout(timeout):
                    result = await self.backend.complete(req, timeout)
            except (LLMTransientError, TimeoutError):
                self.breaker.on_failure()
                raise
            self.breaker.on_success()
            return result

        start = time.perf_counter()
        try:
            completion = await retry_async(
                attempt,
                policy=self.retry,
                is_retryable=_is_transient,
                budget=self.retry_budget,
                deadline=deadline,
                stats=self.stats.retry,
                rng=self._rng,
            )
        except Exception:
            self.stats.failures += 1
            raise
        ms = (time.perf_counter() - start) * 1000
        return self._record(req, key, completion, batch=False, latency_ms=ms)

    async def complete_structured[T: BaseModel](
        self, req: LLMRequest, schema: type[T], *, deadline: Deadline | None = None
    ) -> tuple[T, LLMResponse]:
        """Ask for JSON matching ``schema`` and validate it (raises StructuredOutputError)."""
        if req.json_schema is None:
            req = req.model_copy(update={"json_schema": strict_json_schema(schema)})
        resp = await self.complete(req, deadline=deadline)
        return parse_structured(resp.text, schema), resp

    # ------------------------------------------------------------------ batch

    async def run_batch(
        self,
        reqs: Sequence[LLMRequest],
        *,
        poll_interval_s: float = 30.0,
        max_wait_s: float = 24 * 3600.0,
        resume_batch_id: str | None = None,
    ) -> list[LLMResponse | LLMFailure]:
        """Answer ``reqs`` (same order) via the Batch API; cache hits are not resubmitted.

        Backends without a batch endpoint fall back to sequential :meth:`complete`.
        """
        if not isinstance(self.backend, BatchBackend):
            return [await self._complete_or_fail(r) for r in reqs]
        backend: BatchBackend = self.backend
        keys = [self.key(r) for r in reqs]
        pending: dict[str, LLMRequest] = {}
        for key, req in zip(keys, reqs, strict=True):
            if self._cached(key) is None:
                pending.setdefault(key, req)
        if pending:
            if resume_batch_id is not None:
                # Already submitted (and paid for): reuse the saved custom_id mapping.
                batch_id = resume_batch_id
                id_of = self._load_pending(batch_id)
            else:
                self.preflight(list(pending.values()), batch=True)
                if self.backend.billable and self.guard is not None:
                    self.guard.ensure_open(next(iter(pending.values())).experiment)
                id_of = {key: f"r{i:06d}" for i, key in enumerate(pending)}
                batch_id = await backend.submit_batch(
                    [(id_of[k], r) for k, r in pending.items()], self.timeout_s
                )
                self._save_pending(batch_id, id_of)
                logger.info("llm batch submitted", extra={"batch_id": batch_id, "n": len(pending)})
            await self._wait_batch(backend, batch_id, poll_interval_s, max_wait_s)
            results = await backend.batch_results(batch_id, self.timeout_s)
            by_custom = {cid: key for key, cid in id_of.items()}
            failures: dict[str, LLMFailure] = {}
            for cid, outcome in results.items():
                found = by_custom.get(cid)
                if found is None or found not in pending:
                    continue
                key = found
                if isinstance(outcome, LLMFailure):
                    failures[key] = outcome.model_copy(update={"cache_key": key})
                    continue
                self._record(pending[key], key, outcome, batch=True, latency_ms=0.0)
            self._clear_pending(batch_id)
        else:
            failures = {}
        out: list[LLMResponse | LLMFailure] = []
        for key in keys:
            self.stats.calls += 1
            if key in failures:
                self.stats.failures += 1
                out.append(failures[key])
                continue
            hit = self._cached(key)
            if hit is None:
                self.stats.failures += 1
                out.append(LLMFailure(cache_key=key, error_type="missing", message="no result"))
            else:
                out.append(self._response(hit, key, cost=0.0, cached=True, batch=True, ms=0.0))
        return out

    async def _complete_or_fail(self, req: LLMRequest) -> LLMResponse | LLMFailure:
        try:
            return await self.complete(req)
        except (LLMTransientError, LLMPermanentError, TimeoutError) as exc:
            return LLMFailure(
                cache_key=self.key(req), error_type=type(exc).__name__, message=str(exc)
            )

    async def _wait_batch(
        self, backend: BatchBackend, batch_id: str, poll_interval_s: float, max_wait_s: float
    ) -> None:
        deadline = Deadline.after(max_wait_s)
        while True:
            status = await retry_async(
                lambda: backend.batch_status(batch_id, self.timeout_s),
                policy=self.retry,
                is_retryable=_is_transient,
                rng=self._rng,
            )
            if status.ended:
                return
            if deadline.remaining() <= poll_interval_s:
                raise LLMTransientError(
                    f"batch {batch_id} still running after {max_wait_s:.0f}s; "
                    "resume later with resume_batch_id"
                )
            await asyncio.sleep(poll_interval_s)

    def _save_pending(self, batch_id: str, id_of: dict[str, str]) -> None:
        self.batch_dir.mkdir(parents=True, exist_ok=True)
        (self.batch_dir / f"{batch_id}.json").write_text(
            json.dumps({"batch_id": batch_id, "custom_ids": id_of, "run_id": self.run_id})
        )

    def _load_pending(self, batch_id: str) -> dict[str, str]:
        path = self.batch_dir / f"{batch_id}.json"
        if not path.exists():
            raise LLMConfigError(f"no saved mapping for batch {batch_id} in {self.batch_dir}")
        data: dict[str, Any] = json.loads(path.read_text())
        return {str(k): str(v) for k, v in data["custom_ids"].items()}

    def _clear_pending(self, batch_id: str) -> None:
        (self.batch_dir / f"{batch_id}.json").unlink(missing_ok=True)
