"""In-memory Okapi BM25 over chunk texts: the E3 lexical reference arm.

Postgres ``ts_rank`` (the serving path, FR-K2) has no IDF term. This exact BM25
(``k1 = 1.2``, ``b = 0.75``, Lucene-style IDF) shows how much that costs. Tokenization:
lower-case ``[a-z0-9]+``, a short English stopword list, no stemming (Postgres stems;
the difference is part of what E3 measures).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

from commerce_agent.rag.index import ChunkMeta, Hit

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class BM25Index:
    meta: Sequence[ChunkMeta]
    matrix: sparse.csc_matrix  # (n_docs, n_terms) BM25 term weights, ready to sum
    vocab: dict[str, int]

    @classmethod
    def build(
        cls, meta: Sequence[ChunkMeta], texts: Sequence[str], k1: float = 1.2, b: float = 0.75
    ) -> BM25Index:
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                cols.append(vocab.setdefault(tok, len(vocab)))
                rows.append(i)
        tf = sparse.coo_matrix(
            (
                np.ones(len(rows), dtype=np.float32),
                (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)),
            ),
            shape=(len(texts), len(vocab)),
        ).tocsr()
        tf.sum_duplicates()
        n_docs = max(1, len(texts))
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avg = float(doc_len.mean()) if len(doc_len) else 1.0
        df = np.bincount(tf.indices, minlength=len(vocab))
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        coo = tf.tocoo()
        norm = k1 * (1 - b + b * doc_len[coo.row] / avg)
        weights = coo.data * (k1 + 1) / (coo.data + norm) * idf[coo.col]
        matrix = sparse.csc_matrix((weights.astype(np.float32), (coo.row, coo.col)), shape=tf.shape)
        return cls(meta=meta, matrix=matrix, vocab=vocab)

    def scores(self, query: str) -> npt.NDArray[np.float32]:
        cols = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not cols:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return np.asarray(self.matrix[:, cols].sum(axis=1), dtype=np.float32).ravel()

    def search(self, query: str, k: int, allowed: npt.NDArray[np.bool_]) -> list[Hit]:
        s = np.where(allowed, self.scores(query), -np.inf)
        positive = int(((s > 0) & allowed).sum())
        k = min(k, positive)
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        order = sorted(top.tolist(), key=lambda i: (-float(s[i]), self.meta[i].chunk_id))
        return [Hit(self.meta[i].chunk_id, self.meta[i].item_id, float(s[i])) for i in order]
