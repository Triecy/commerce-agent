"""Claude prices and cost arithmetic (ADR-0006, NFR-4).

Prices in USD per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing,
checked 2026-11-25 (recorded in ADR-0006, "P2 budget review"). Re-check them at every
budget review; a price change is a reason to re-estimate, not to edit this table silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from commerce_agent.common.llm.types import HAIKU, OPUS, SONNET, LLMRequest, Usage

BATCH_DISCOUNT = 0.5
PRICES_CHECKED = "2026-11-25"
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
# Conservative token estimate for planning: English is ~4 chars/token; Haiku 5.5's
# tokenizer counts ~30% more tokens, so 3 chars/token covers every model.
CHARS_PER_TOKEN = 3.0


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input: float
    output: float
    cache_write: float  # 5-minute TTL
    cache_read: float
    # Haiku 5.5 charges more above 100k prompt tokens.
    long_prompt_threshold: int | None = None
    long_input: float = 0.0
    long_output: float = 0.0


PRICES: dict[str, ModelPrice] = {
    HAIKU: ModelPrice(0.10, 0.50, 0.125, 0.01, 100_000, 0.50, 2.50),
    SONNET: ModelPrice(2.0, 10.0, 2.50, 0.10),
    OPUS: ModelPrice(4.0, 20.0, 5.0, 0.20),
}


def price_of(model: str) -> ModelPrice:
    try:
        return PRICES[model]
    except KeyError:
        raise KeyError(f"no price for model {model!r}; add it to pricing.PRICES") from None


def cost_usd(model: str, usage: Usage, *, batch: bool) -> float:
    p = price_of(model)
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    inp, out = p.input, p.output
    if p.long_prompt_threshold is not None and prompt > p.long_prompt_threshold:
        inp, out = p.long_input, p.long_output
    total = (
        usage.input_tokens * inp
        + usage.output_tokens * out
        + usage.cache_write_tokens * p.cache_write
        + usage.cache_read_tokens * p.cache_read
    ) / 1_000_000
    return total * (BATCH_DISCOUNT if batch else 1.0)


def estimate_tokens(req: LLMRequest) -> tuple[int, int]:
    """(input, output) tokens for planning. Output defaults to ``max_tokens`` (worst case)."""
    input_tokens = math.ceil(req.text_chars() / CHARS_PER_TOKEN) + 8 * len(req.messages)
    output_tokens = req.expected_output_tokens or req.max_tokens
    return input_tokens, output_tokens


def estimate_cost(req: LLMRequest, *, batch: bool) -> float:
    inp, out = estimate_tokens(req)
    return cost_usd(req.model, Usage(input_tokens=inp, output_tokens=out), batch=batch)
