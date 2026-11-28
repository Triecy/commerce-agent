"""Claude backend: the **only** module that imports the vendor SDK (FR-O7, ADR-0006).

* SDK retries are disabled (``max_retries=0``): :class:`LLMClient` owns retries, so the
  retry budget and the cost guard see every attempt.
* Every call passes an explicit ``timeout``.
* Vendor exceptions are mapped to ``LLMTransientError`` / ``LLMPermanentError``.
* No ``temperature`` / ``top_p``: the 5.5 models accept only the defaults.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anthropic

from commerce_agent.common.llm.client import BatchStatus
from commerce_agent.common.llm.errors import (
    LLMConfigError,
    LLMPermanentError,
    LLMTransientError,
)
from commerce_agent.common.llm.types import Completion, LLMFailure, LLMRequest, Usage

_TRANSIENT_STATUS = frozenset({408, 409, 429})


def _map_error(exc: Exception) -> Exception:
    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return LLMTransientError(f"claude connection/timeout: {exc}")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        if status in _TRANSIENT_STATUS or status >= 500:
            return LLMTransientError(f"claude HTTP {status}: {exc.message}")
        return LLMPermanentError(f"claude HTTP {status}: {exc.message}")
    return exc


def request_params(req: LLMRequest) -> dict[str, Any]:
    """Messages API parameters for one request (also used inside batch requests)."""
    params: dict[str, Any] = {
        "model": req.model,
        "max_tokens": req.max_tokens,
        "messages": [m.model_dump() for m in req.messages],
    }
    if req.system:
        block: dict[str, Any] = {"type": "text", "text": req.system}
        if req.cache_system:
            block["cache_control"] = {"type": "ephemeral"}
        params["system"] = [block]
    output_config: dict[str, Any] = {}
    if req.effort is not None:
        output_config["effort"] = req.effort
    if req.json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": req.json_schema}
    if output_config:
        params["output_config"] = output_config
    return params


def _completion(message: Any) -> Completion:
    text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
    u = message.usage
    return Completion(
        text=text,
        model=str(message.model),
        stop_reason=message.stop_reason,
        usage=Usage(
            input_tokens=int(u.input_tokens or 0),
            output_tokens=int(u.output_tokens or 0),
            cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
            cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        ),
    )


class ClaudeBackend:
    def __init__(self, api_key: str, *, http_client: Any | None = None) -> None:
        if not api_key:
            raise LLMConfigError(
                "ANTHROPIC_API_KEY is not set; put it in the environment or the git-ignored .env"
            )
        kwargs: dict[str, Any] = {"api_key": api_key, "max_retries": 0}
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = anthropic.AsyncAnthropic(**kwargs)

    @property
    def provider(self) -> str:
        return "claude"

    @property
    def billable(self) -> bool:
        return True

    async def complete(self, req: LLMRequest, timeout_s: float) -> Completion:
        try:
            message = await self._client.messages.create(**request_params(req), timeout=timeout_s)
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        return _completion(message)

    async def submit_batch(self, items: Sequence[tuple[str, LLMRequest]], timeout_s: float) -> str:
        requests = [{"custom_id": cid, "params": request_params(req)} for cid, req in items]
        try:
            batch = await self._client.messages.batches.create(
                requests=requests,  # type: ignore[arg-type]
                timeout=timeout_s,
            )
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        return str(batch.id)

    async def batch_status(self, batch_id: str, timeout_s: float) -> BatchStatus:
        try:
            batch = await self._client.messages.batches.retrieve(batch_id, timeout=timeout_s)
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        counts = batch.request_counts
        return BatchStatus(
            ended=batch.processing_status == "ended",
            processing=int(counts.processing),
            succeeded=int(counts.succeeded),
            errored=int(counts.errored),
        )

    async def batch_results(
        self, batch_id: str, timeout_s: float
    ) -> dict[str, Completion | LLMFailure]:
        out: dict[str, Completion | LLMFailure] = {}
        try:
            decoder = await self._client.messages.batches.results(batch_id, timeout=timeout_s)
            async for item in decoder:
                result = item.result
                if result.type == "succeeded":
                    out[item.custom_id] = _completion(result.message)
                else:
                    detail = getattr(getattr(result, "error", None), "error", None)
                    out[item.custom_id] = LLMFailure(
                        cache_key="",
                        error_type=str(result.type),
                        message=str(getattr(detail, "message", "") or result.type),
                    )
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        return out
