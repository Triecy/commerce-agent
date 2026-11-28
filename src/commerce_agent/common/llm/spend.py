"""``make llm-spend``: actual LLM spend per experiment against the ADR-0006 caps (NFR-4)."""

from __future__ import annotations

import argparse
from pathlib import Path

from commerce_agent.common.llm.budget import (
    DEFAULT_LEDGER,
    EXPERIMENT_CAPS_USD,
    TOTAL_BUDGET_USD,
    SpendLedger,
)


def render(ledger: SpendLedger) -> str:
    spent = ledger.spent_by_experiment()
    calls: dict[str, int] = {}
    for r in ledger.records():
        calls[str(r["experiment"])] = calls.get(str(r["experiment"]), 0) + 1
    lines = [
        f"LLM spend from {ledger.path} (USD)",
        "",
        f"{'experiment':<12}{'calls':>8}{'spent':>12}{'cap':>10}{'left':>10}",
    ]
    for name in sorted(set(EXPERIMENT_CAPS_USD) | set(spent)):
        cap = EXPERIMENT_CAPS_USD.get(name)
        s = spent.get(name, 0.0)
        cap_s = f"{cap:>10.2f}" if cap is not None else f"{'-':>10}"
        left_s = f"{cap - s:>10.2f}" if cap is not None else f"{'-':>10}"
        lines.append(f"{name:<12}{calls.get(name, 0):>8}{s:>12.4f}{cap_s}{left_s}")
    total = sum(spent.values())
    lines += [
        "",
        f"total spent {total:.4f} of {TOTAL_BUDGET_USD:.2f}; left {TOTAL_BUDGET_USD - total:.2f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    args = parser.parse_args(argv)
    print(render(SpendLedger(args.ledger)))


if __name__ == "__main__":
    main()
