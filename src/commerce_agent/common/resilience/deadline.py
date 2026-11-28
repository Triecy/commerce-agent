"""Request-level deadlines (CLAUDE.md §7.3).

A :class:`Deadline` is created once at the edge of a request and passed down. Every
external call takes ``min(own timeout, deadline.remaining())`` as its enforced timeout,
so nested calls can never outlive the request that started them.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field


class DeadlineExceeded(TimeoutError):  # noqa: N818 - reads better at call sites
    """The request-level deadline passed before (or while) the call could run."""


@dataclass(frozen=True, slots=True)
class Deadline:
    """An absolute point on a monotonic clock."""

    at: float
    clock: Callable[[], float] = field(default=time.monotonic, compare=False, repr=False)

    @classmethod
    def after(cls, seconds: float, clock: Callable[[], float] = time.monotonic) -> Deadline:
        if seconds <= 0:
            raise ValueError("deadline must be in the future")
        return cls(at=clock() + seconds, clock=clock)

    def remaining(self) -> float:
        return self.at - self.clock()

    def expired(self) -> bool:
        return self.remaining() <= 0

    def timeout_for(self, own_timeout_s: float) -> float:
        """The timeout to enforce for one call; raises if nothing is left."""
        left = self.remaining()
        if left <= 0:
            raise DeadlineExceeded("request deadline already passed")
        return min(own_timeout_s, left)


def effective_timeout(own_timeout_s: float, deadline: Deadline | None) -> float:
    if own_timeout_s <= 0:
        raise ValueError("timeout must be positive")
    return own_timeout_s if deadline is None else deadline.timeout_for(own_timeout_s)
