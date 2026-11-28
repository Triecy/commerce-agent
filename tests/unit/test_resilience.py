"""Resilience primitives used by LLMClient (CLAUDE.md §7.3; reused by FR-S* in P7)."""

from __future__ import annotations

import asyncio
import random

import pytest

from commerce_agent.common.resilience.breaker import BreakerState, CircuitBreaker, CircuitOpenError
from commerce_agent.common.resilience.deadline import Deadline, DeadlineExceeded, effective_timeout
from commerce_agent.common.resilience.retry import RetryBudget, RetryPolicy, retry_async


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_deadline_caps_timeouts() -> None:
    clock = Clock()
    d = Deadline.after(2.0, clock)
    assert effective_timeout(5.0, d) == 2.0
    assert effective_timeout(1.0, d) == 1.0
    clock.t = 3.0
    with pytest.raises(DeadlineExceeded):
        effective_timeout(1.0, d)


def test_backoff_is_bounded_full_jitter() -> None:
    policy = RetryPolicy(max_attempts=5, base_delay_s=0.5, max_delay_s=4.0)
    rng = random.Random(0)
    for i in range(6):
        assert 0 <= policy.backoff(i, rng) <= min(4.0, 0.5 * 2**i)


def test_retry_budget_limits_retry_storms() -> None:
    budget = RetryBudget(ratio=0.0, min_retries=1)
    calls = 0

    async def always_fails() -> None:
        nonlocal calls
        calls += 1
        raise ConnectionError("down")

    async def no_sleep(_: float) -> None:
        return None

    policy = RetryPolicy(max_attempts=5, base_delay_s=0, max_delay_s=0)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            asyncio.run(
                retry_async(
                    always_fails,
                    policy=policy,
                    is_retryable=lambda e: True,
                    budget=budget,
                    sleep=no_sleep,
                )
            )
    assert calls == 3  # 2 first attempts + 1 retry allowed by the budget


def test_retry_stops_when_deadline_would_pass() -> None:
    clock = Clock()

    async def fails() -> None:
        raise ConnectionError

    policy = RetryPolicy(max_attempts=5, base_delay_s=10, max_delay_s=10)
    with pytest.raises(DeadlineExceeded):
        asyncio.run(
            retry_async(
                fails,
                policy=policy,
                is_retryable=lambda e: True,
                deadline=Deadline(at=0.001, clock=clock),
                rng=random.Random(1),
            )
        )


def test_breaker_opens_then_half_opens() -> None:
    clock = Clock()
    b = CircuitBreaker(name="x", failure_threshold=2, reset_timeout_s=10, clock=clock)
    b.on_failure()
    b.on_failure()
    assert b.state is BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        b.before_call()
    clock.t = 10.0
    b.before_call()
    assert b.state is BreakerState.HALF_OPEN
    b.on_failure()
    assert b.state is BreakerState.OPEN
    clock.t = 25.0
    b.before_call()
    b.on_success()
    assert b.state is BreakerState.CLOSED and b.failures == 0
