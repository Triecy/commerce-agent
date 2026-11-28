"""Retries with exponential backoff, full jitter and a retry budget (CLAUDE.md §7.3).

Only call sites that are safe to repeat may use :func:`retry_async`; the caller decides
which exceptions are retryable. The :class:`RetryBudget` caps retries to a fraction of
first attempts, so a failing dependency is not hammered by a retry storm.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from commerce_agent.common.resilience.deadline import Deadline, DeadlineExceeded


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_s < 0 or self.max_delay_s < self.base_delay_s:
            raise ValueError("need 0 <= base_delay_s <= max_delay_s")

    def backoff(self, retry_index: int, rng: random.Random) -> float:
        """Full jitter: uniform in ``[0, min(max, base * 2**retry_index)]``."""
        ceiling = min(self.max_delay_s, self.base_delay_s * (2**retry_index))
        return rng.uniform(0.0, ceiling)


@dataclass(slots=True)
class RetryBudget:
    """Retries allowed = ``min_retries + ratio * first attempts`` (counted per process)."""

    ratio: float = 0.2
    min_retries: int = 10
    attempts: int = 0
    retries: int = 0

    def record_attempt(self) -> None:
        self.attempts += 1

    def try_spend(self) -> bool:
        if self.retries >= self.min_retries + self.ratio * self.attempts:
            return False
        self.retries += 1
        return True


@dataclass(slots=True)
class RetryStats:
    calls: int = 0
    retries: int = 0
    budget_exhausted: int = 0


async def retry_async[T](
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    is_retryable: Callable[[BaseException], bool],
    budget: RetryBudget | None = None,
    deadline: Deadline | None = None,
    stats: RetryStats | None = None,
    rng: random.Random | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run ``fn`` until it succeeds, fails permanently, or retries run out."""
    rng = rng or random.Random()  # noqa: S311 - jitter, not security
    if budget is not None:
        budget.record_attempt()
    if stats is not None:
        stats.calls += 1
    attempt = 0
    while True:
        try:
            return await fn()
        except BaseException as exc:
            attempt += 1
            if isinstance(exc, DeadlineExceeded) or not is_retryable(exc):
                raise
            if attempt >= policy.max_attempts:
                raise
            if budget is not None and not budget.try_spend():
                if stats is not None:
                    stats.budget_exhausted += 1
                raise
            delay = policy.backoff(attempt - 1, rng)
            if deadline is not None and deadline.remaining() <= delay:
                raise DeadlineExceeded("no time left for another attempt") from exc
            if stats is not None:
                stats.retries += 1
            await sleep(delay)
