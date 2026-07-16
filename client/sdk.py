"""Unified HTTP client mirroring the "one client, many model tasks" shape:
encode / score / extract / generate all go through one object talking to
one running server, instead of a separate client per model.

Uses only the standard library (urllib) so importing this client never
requires installing anything beyond Python itself.
"""
from __future__ import annotations

import json
import urllib.request
from typing import List, Optional


class ServingHubClient:
    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def encode(self, texts: List[str], model: str = "hashing-encoder-v1") -> List[List[float]]:
        result = self._post("/v1/encode", {"model": model, "texts": texts})
        return result["embeddings"]

    def score(self, query: str, candidates: List[str], model: str = "tfidf-reranker-v1") -> List[dict]:
        result = self._post("/v1/score", {"model": model, "query": query, "candidates": candidates})
        return result["scores"]

    def extract(self, text: str, labels: Optional[List[str]] = None, model: str = "heuristic-ner-v1") -> List[dict]:
        result = self._post("/v1/extract", {"model": model, "text": text, "labels": labels})
        return result["entities"]

    def generate(
        self,
        prompt: str,
        model: str = "template-generator-v1",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> dict:
        return self._post(
            "/v1/generate",
            {"model": model, "prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": temperature},
        )
