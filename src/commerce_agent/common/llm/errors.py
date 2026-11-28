"""Errors raised by :class:`LLMClient` and its backends (FR-O7).

Backends translate vendor exceptions into these, so business code never sees (or
imports) a vendor SDK type.
"""

from __future__ import annotations


class LLMError(RuntimeError):
    """Base class."""


class LLMTransientError(LLMError):
    """Safe to retry: rate limit, overload, 5xx, timeout, connection failure."""


class LLMPermanentError(LLMError):
    """Retrying will not help: bad request, auth, permission, not found."""


class StructuredOutputError(LLMError):
    """The response could not be parsed / validated against the requested schema."""


class BudgetExceededError(LLMError):
    """The estimated or actual spend would break an ADR-0006 cap (NFR-4)."""


class LLMConfigError(LLMError):
    """The client is misconfigured (missing key, unknown provider or model)."""
