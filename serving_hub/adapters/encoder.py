"""Lightweight stand-in for a learned sentence-embedding model (e.g.
sentence-transformers/all-MiniLM-L6-v2).

Uses scikit-learn's HashingVectorizer -- the "hashing trick" -- to map text
to a fixed-size dense vector with no training step and no model download.
It won't capture semantics the way a transformer embedding does, but it
gives every downstream piece (batching, registry, HTTP contract) something
real to work with. Swap in sentence-transformers by replacing this file's
`run()` body; the adapter interface doesn't change.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import HashingVectorizer

from .base import ModelAdapter


class HashingEncoderAdapter(ModelAdapter):
    cost_mb = 90.0  # ~matches the real MiniLM checkpoint size this stands in for

    def __init__(self, n_features: int = 384) -> None:
        super().__init__()
        self.n_features = n_features
        self._vectorizer: HashingVectorizer | None = None

    def load(self) -> None:
        self._vectorizer = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            norm="l2",
        )

    def run(self, *, texts: list[str]) -> list[list[float]]:
        self.ensure_loaded()
        assert self._vectorizer is not None
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().astype(float).tolist()
