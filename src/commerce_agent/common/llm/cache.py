"""On-disk prompt -> response cache (FR-O7, ADR-0006, ADR-0009).

The key is SHA-256 over the canonical JSON of everything that can change the response
(provider, model, system, messages, max_tokens, effort, schema). A cached evaluation
re-run therefore makes zero real calls and returns byte-identical text.

Entries contain prompts, and prompts contain review text, so the cache lives under the
git-ignored ``data/`` tree and is never committed (SPEC §5.4).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from commerce_agent.common.llm.types import Completion, LLMRequest

DEFAULT_CACHE_DIR = Path("data/cache/llm")


def cache_key(req: LLMRequest, provider: str) -> str:
    material = json.dumps(
        req.key_material(provider), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, root: Path = DEFAULT_CACHE_DIR) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / "responses" / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        path = self._path(key)
        if not path.exists():
            return None
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return Completion.model_validate(data["completion"])

    def put(self, key: str, req: LLMRequest, completion: Completion, *, batch: bool) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "key": key,
            "batch": batch,
            "request": req.model_dump(mode="json"),
            "completion": completion.model_dump(mode="json"),
        }
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def __contains__(self, key: str) -> bool:
        return self._path(key).exists()
