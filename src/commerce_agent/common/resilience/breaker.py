"""A small circuit breaker (closed -> open -> half-open), CLAUDE.md §7.3.

After ``failure_threshold`` consecutive failures the breaker opens and calls fail fast
with :class:`CircuitOpenError`. After ``reset_timeout_s`` one trial call is let through
(half-open); success closes the breaker, failure opens it again.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum


class CircuitOpenError(RuntimeError):
    """The dependency is considered down; the call was not attempted."""


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(slots=True)
class CircuitBreaker:
    name: str
    failure_threshold: int = 5
    reset_timeout_s: float = 30.0
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    state: BreakerState = BreakerState.CLOSED
    failures: int = 0
    opened_at: float = 0.0

    def before_call(self) -> None:
        if self.state is BreakerState.OPEN:
            if self.clock() - self.opened_at >= self.reset_timeout_s:
                self.state = BreakerState.HALF_OPEN
            else:
                raise CircuitOpenError(f"circuit '{self.name}' is open")

    def on_success(self) -> None:
        self.state = BreakerState.CLOSED
        self.failures = 0

    def on_failure(self) -> None:
        self.failures += 1
        if self.state is BreakerState.HALF_OPEN or self.failures >= self.failure_threshold:
            self.state = BreakerState.OPEN
            self.opened_at = self.clock()
