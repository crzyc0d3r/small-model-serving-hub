"""Lightweight stand-in for a learned cross-encoder reranker (e.g.
cross-encoder/ms-marco-MiniLM-L-6-v2).

Cross-encoders jointly score a (query, candidate) pair with a transformer.
This adapter scores the same pair with TF-IDF cosine similarity instead --
a classical, real lexical-relevance signal, computed fresh per request (no
training step, no model download). Swap in a real cross-encoder by
replacing this file's `run()` body; the adapter interface doesn't change.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .base import ModelAdapter


class TfidfRerankerAdapter(ModelAdapter):
    cost_mb = 90.0  # ~matches the real cross-encoder checkpoint size this stands in for

    def load(self) -> None:
        return  # stateless: a fresh TfidfVectorizer is fit per request in run()

    def run(self, *, query: str, candidates: list[str]) -> list[dict]:
        self.ensure_loaded()
        if not candidates:
            return []
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform([query, *candidates])
        query_vec, candidate_vecs = matrix[0], matrix[1:]
        scores = cosine_similarity(query_vec, candidate_vecs)[0]
        ranked = sorted(
            ({"item_id": f"item-{i}", "score": float(s)} for i, s in enumerate(scores)),
            key=lambda r: r["score"],
            reverse=True,
        )
        for rank, r in enumerate(ranked):
            r["rank"] = rank
        return ranked
