"""Build an :class:`LLMClient` from settings (FR-O7).

``LLM_PROVIDER`` selects the backend: ``fake`` (default; CI and tests), ``ollama``
(local debugging) or ``claude`` (needs ``ANTHROPIC_API_KEY``; evaluation runs).
The Claude backend is imported lazily so that the vendor SDK is loaded only when used.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from commerce_agent.common.config import Settings, get_settings
from commerce_agent.common.llm.budget import BudgetGuard, SpendLedger
from commerce_agent.common.llm.cache import ResponseCache
from commerce_agent.common.llm.client import LLMBackend, LLMClient
from commerce_agent.common.llm.errors import LLMConfigError
from commerce_agent.common.llm.fake import FakeBackend
from commerce_agent.common.llm.ollama import OllamaBackend
from commerce_agent.common.resilience.retry import RetryPolicy


def make_backend(settings: Settings) -> LLMBackend:
    if settings.llm_provider == "fake":
        return FakeBackend()
    if settings.llm_provider == "ollama":
        return OllamaBackend(base_url=settings.ollama_base_url)
    if settings.llm_provider == "claude":
        module = importlib.import_module("commerce_agent.common.llm.claude")
        backend: LLMBackend = module.ClaudeBackend(settings.anthropic_api_key.get_secret_value())
        return backend
    raise LLMConfigError(f"unknown LLM_PROVIDER {settings.llm_provider!r}")


def make_llm_client(
    settings: Settings | None = None,
    *,
    backend: LLMBackend | None = None,
    run_id: str | None = None,
) -> LLMClient:
    settings = settings or get_settings()
    backend = backend or make_backend(settings)
    cache_dir = Path(settings.llm_cache_dir)
    return LLMClient(
        backend,
        cache=ResponseCache(cache_dir),
        guard=BudgetGuard(SpendLedger(Path(settings.llm_ledger_path))),
        timeout_s=settings.llm_timeout_s,
        retry=RetryPolicy(max_attempts=settings.llm_max_attempts),
        run_id=run_id,
    )
