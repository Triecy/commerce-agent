"""Provider-neutral request / response types for :class:`LLMClient` (FR-O7).

Sampling parameters (``temperature``, ``top_p``) are deliberately absent: the Claude 5.5
models accept only their defaults. Reproducibility comes from the on-disk response cache
instead (ADR-0006, ADR-0009).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["user", "assistant"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Model IDs used by the project (ADR-0006 model split).
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class LLMRequest(BaseModel):
    """One completion request.

    Fields under "accounting" do not change the response and are excluded from the cache
    key, so the same prompt run for two purposes hits the same cache entry.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    messages: tuple[Message, ...] = Field(min_length=1)
    system: str = ""
    max_tokens: int = Field(gt=0, le=128_000)
    effort: Effort | None = None
    json_schema: dict[str, Any] | None = None
    # Mark the system prompt as a prompt-cache prefix (Claude only; ignored elsewhere).
    cache_system: bool = False

    # accounting (not part of the cache key)
    experiment: str = "dev"
    purpose: str = ""
    expected_output_tokens: int | None = Field(default=None, gt=0)

    def key_material(self, provider: str) -> dict[str, Any]:
        return {
            "provider": provider,
            "model": self.model,
            "system": self.system,
            "messages": [m.model_dump() for m in self.messages],
            "max_tokens": self.max_tokens,
            "effort": self.effort,
            "json_schema": self.json_schema,
            "cache_system": self.cache_system,
        }

    def text_chars(self) -> int:
        return len(self.system) + sum(len(m.content) for m in self.messages)


def user(content: str) -> tuple[Message, ...]:
    """Shorthand for a single user turn."""
    return (Message(role="user", content=content),)


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


class Completion(BaseModel):
    """What a backend returns for one request (before cost and cache bookkeeping)."""

    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    stop_reason: str | None = None
    usage: Usage = Usage()


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    stop_reason: str | None
    usage: Usage
    cost_usd: float
    cached: bool
    batch: bool
    latency_ms: float
    cache_key: str


class LLMFailure(BaseModel):
    """A batch item that did not produce a response."""

    model_config = ConfigDict(frozen=True)

    cache_key: str
    error_type: str
    message: str
