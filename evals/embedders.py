"""Eval-side embedders for offline, credential-free retrieval experiments.

- ``hash_embedder``: the engine's deterministic SHA-256 embedding. It is
  *not* semantically meaningful — using it measures pipeline mechanics
  only, and is labeled as such in every report.
- ``TfidfEmbedder``: fitted TF-IDF with L2 normalization. Lexical-
  statistical similarity that is genuinely measurable offline, so
  dense-vs-lexical-vs-hybrid comparisons on this corpus are real
  experiments, not mock performance.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rag_engine.core.embeddings import hash_embedding

_TOKEN_RE = re.compile(r"[a-z0-9.]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def hash_embedder(texts: list[str], dim: int = 768) -> list[list[float]]:
    """Deterministic but semantically meaningless (labeled in reports)."""
    return [hash_embedding(t, dim) for t in texts]


class TfidfEmbedder:
    """Fit-on-corpus TF-IDF; queries use the same vocabulary."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, corpus_texts: list[str]) -> "TfidfEmbedder":
        doc_freq: Counter = Counter()
        docs_tokens = []
        for text in corpus_texts:
            tokens = set(tokenize(text))
            docs_tokens.append(tokens)
            for token in tokens:
                doc_freq[token] += 1
        for token in sorted(doc_freq):
            self.vocab[token] = len(self.vocab)
        n = len(corpus_texts) or 1
        self.idf = [
            math.log((1 + n) / (1 + doc_freq[token])) + 1.0 for token in sorted(doc_freq)
        ]
        return self

    @property
    def dim(self) -> int:
        return len(self.vocab)

    def _vector(self, tokens: list[str]) -> list[float]:
        vec = [0.0] * len(self.vocab)
        counts = Counter(tokens)
        total = len(tokens) or 1
        for token, count in counts.items():
            idx = self.vocab.get(token)
            if idx is None:
                continue
            tf = count / total
            vec[idx] = tf * self.idf[idx]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def transform(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(tokenize(t)) for t in texts]
