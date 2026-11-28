"""Spend ledger and per-experiment caps (NFR-4, ADR-0006 "P2 budget review").

* :class:`SpendLedger` appends one JSON line per **billable** call (cache hits and the
  Fake / Ollama backends cost nothing and are not recorded). A line holds IDs, token
  counts and cost only, never prompt or response text, so the ledger is committed
  (``docs/results/llm-spend.jsonl``) and the actual spend is auditable from a checkout.
* :class:`BudgetGuard` refuses a run whose estimate would push an experiment over its cap
  or the project over the total, and stops a run once its actual spend reaches the cap.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from commerce_agent.common.llm.errors import BudgetExceededError

DEFAULT_LEDGER = Path("docs/results/llm-spend.jsonl")

# ADR-0006, P2 budget review (2026-11-25). Changing these needs a SPEC §15 changelog row.
TOTAL_BUDGET_USD = 110.0
EXPERIMENT_CAPS_USD: Mapping[str, float] = {
    "E4": 48.0,
    "E5": 50.0,
    "FR-O6": 2.0,
    "FR-M": 2.0,
    "dev": 8.0,
}


@dataclass(frozen=True, slots=True)
class SpendRecord:
    run_id: str
    experiment: str
    purpose: str
    model: str
    batch: bool
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    cost_usd: float
    cache_key: str
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {
                "ts": round(self.ts, 3),
                "run_id": self.run_id,
                "experiment": self.experiment,
                "purpose": self.purpose,
                "model": self.model,
                "batch": self.batch,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cost_usd": round(self.cost_usd, 9),
                "cache_key": self.cache_key[:16],
            },
            sort_keys=True,
        )


class SpendLedger:
    def __init__(self, path: Path = DEFAULT_LEDGER) -> None:
        self.path = path

    def append(self, record: SpendRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(record.to_json() + "\n")

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def spent_by_experiment(self) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for r in self.records():
            totals[str(r["experiment"])] += float(r["cost_usd"])
        return dict(totals)


class BudgetGuard:
    """Caps from ADR-0006; totals are read from the ledger once and kept in memory."""

    def __init__(
        self,
        ledger: SpendLedger,
        caps: Mapping[str, float] = EXPERIMENT_CAPS_USD,
        total: float = TOTAL_BUDGET_USD,
    ) -> None:
        self.ledger = ledger
        self.caps = dict(caps)
        self.total = total
        self._spent: dict[str, float] = defaultdict(float, ledger.spent_by_experiment())

    def spent(self) -> dict[str, float]:
        return dict(self._spent)

    def charge(self, record: SpendRecord) -> None:
        """Record one billable call (ledger file + in-memory totals)."""
        self.ledger.append(record)
        self._spent[record.experiment] += record.cost_usd

    def remaining(self, experiment: str) -> tuple[float, float]:
        """(left under the experiment cap, left under the total)."""
        cap = self._cap(experiment)
        return cap - self._spent.get(experiment, 0.0), self.total - sum(self._spent.values())

    def _cap(self, experiment: str) -> float:
        if experiment not in self.caps:
            raise BudgetExceededError(
                f"experiment {experiment!r} has no cap in ADR-0006; known: {sorted(self.caps)}"
            )
        return self.caps[experiment]

    def authorize(self, experiment: str, estimate_usd: float) -> None:
        """Preflight (NFR-4): refuse if the estimate does not fit both limits."""
        left_cap, left_total = self.remaining(experiment)
        if estimate_usd > left_cap:
            raise BudgetExceededError(
                f"{experiment}: estimate USD {estimate_usd:.2f} exceeds the remaining cap "
                f"USD {left_cap:.2f}"
            )
        if estimate_usd > left_total:
            raise BudgetExceededError(
                f"estimate USD {estimate_usd:.2f} exceeds the remaining total USD {left_total:.2f}"
            )

    def ensure_open(self, experiment: str) -> None:
        """Before each real call: stop once actual spend has reached a limit."""
        left_cap, left_total = self.remaining(experiment)
        if left_cap <= 0 or left_total <= 0:
            raise BudgetExceededError(
                f"{experiment}: budget reached (cap left USD {left_cap:.2f}, "
                f"total left USD {left_total:.2f}); further calls refused"
            )
