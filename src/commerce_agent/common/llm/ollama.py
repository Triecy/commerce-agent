"""Local Ollama backend over its HTTP API (FR-O7). Development and debugging only.

ADR-0006: evaluation results count only if produced with Claude. Ollama has no batch
endpoint, so :meth:`LLMClient.run_batch` falls back to sequential calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from commerce_agent.common.llm.errors import LLMPermanentError, LLMTransientError
from commerce_agent.common.llm.types import Completion, LLMRequest, Usage


@dataclass
class OllamaBackend:
    base_url: str = "http://localhost:11434"
    # Maps project model IDs to local models; unknown IDs are passed through.
    model_map: dict[str, str] | None = None
    transport: httpx.AsyncBaseTransport | None = None

    @property
    def provider(self) -> str:
        return "ollama"

    @property
    def billable(self) -> bool:
        return False

    def _payload(self, req: LLMRequest) -> dict[str, Any]:
        messages = [{"role": "system", "content": req.system}] if req.system else []
        messages += [m.model_dump() for m in req.messages]
        payload: dict[str, Any] = {
            "model": (self.model_map or {}).get(req.model, req.model),
            "messages": messages,
            "stream": False,
            "options": {"num_predict": req.max_tokens, "seed": 0, "temperature": 0},
        }
        if req.json_schema is not None:
            payload["format"] = req.json_schema
        return payload

    async def complete(self, req: LLMRequest, timeout_s: float) -> Completion:
        async with httpx.AsyncClient(
            base_url=self.base_url, timeout=timeout_s, transport=self.transport
        ) as http:
            try:
                resp = await http.post("/api/chat", json=self._payload(req))
            except httpx.TimeoutException as exc:
                raise LLMTransientError(f"ollama timeout: {exc}") from exc
            except httpx.TransportError as exc:
                raise LLMTransientError(f"ollama connection error: {exc}") from exc
        if resp.status_code == 429 or resp.status_code >= 500:
            raise LLMTransientError(f"ollama HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise LLMPermanentError(f"ollama HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
        return Completion(
            text=str(body.get("message", {}).get("content", "")),
            model=str(body.get("model", req.model)),
            stop_reason=str(body.get("done_reason") or "stop"),
            usage=Usage(
                input_tokens=int(body.get("prompt_eval_count") or 0),
                output_tokens=int(body.get("eval_count") or 0),
            ),
        )
