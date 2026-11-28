"""Cross-encoder reranking stage (FR-K3).

Default model: ``cross-encoder/ms-marco-MiniLM-L6-v2``. Verified 2026-11-26 via the
Hugging Face API: license ``apache-2.0``, revision pinned below. It was trained on MS
MARCO, whose terms allow non-commercial research use only; this project is
non-commercial (ADR-0002), and ADR-0014 records the constraint. Runs on CPU, lazily
imported from the optional ``ml`` group; unit tests use :class:`OverlapReranker`.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from commerce_agent.common.embedding import import_sentence_transformers, realign_parameters

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
_TOKEN = re.compile(r"[a-z0-9]+")


class Reranker(Protocol):
    @property
    def identity(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


@functools.lru_cache(maxsize=2)
def _load_cross_encoder(name: str, revision: str, max_length: int, device: str) -> Any:
    module = import_sentence_transformers()
    model = module.CrossEncoder(name, revision=revision, max_length=max_length, device=device)
    realign_parameters(model.model)  # misaligned weights produced NaN scores (see helper)
    return model


class RerankerError(RuntimeError):
    """The reranker produced unusable scores (NaN / inf)."""


def check_finite(scores: Sequence[float], identity: str) -> list[float]:
    """Fail loudly: NaN sort keys silently keep the input order, which hides a broken model."""
    bad = sum(1 for s in scores if not math.isfinite(s))
    if bad:
        raise RerankerError(f"{identity}: {bad} of {len(scores)} scores are not finite")
    return list(scores)


@dataclass(frozen=True, slots=True)
class CrossEncoderReranker:
    model_name: str = DEFAULT_RERANKER
    revision: str = DEFAULT_RERANKER_REVISION
    max_length: int = 512
    batch_size: int = 32
    device: str = "cpu"

    @property
    def identity(self) -> str:
        return f"{self.model_name}@{self.revision}:len{self.max_length}"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        model = _load_cross_encoder(self.model_name, self.revision, self.max_length, self.device)
        scores = model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return check_finite([float(s) for s in scores], self.identity)


@dataclass(frozen=True, slots=True)
class OverlapReranker:
    """Deterministic stand-in for tests: share of query tokens present in the text."""

    @property
    def identity(self) -> str:
        return "overlap"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(_TOKEN.findall(query.lower()))
        out = []
        for t in texts:
            tokens = set(_TOKEN.findall(t.lower()))
            out.append(len(q & tokens) / len(q) if q else 0.0)
        return out
