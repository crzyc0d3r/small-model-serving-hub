"""Common interface every model adapter implements.

Real deployments would back these with actual neural networks (a learned
sentence embedder, a cross-encoder reranker, a NER model, a small causal
LM). The adapters in this repo intentionally use lightweight classical-ML
and rule-based techniques instead, so the whole stack installs and runs in
seconds with no GPU and no multi-hundred-megabyte model download -- swap
any one of them out independently without touching the server, registry,
or batching layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ModelAdapter(ABC):
    #: approximate memory footprint in MB, used by the registry's LRU
    #: eviction so it can demonstrate real memory-budget pressure even
    #: though these particular adapters are each individually tiny. Set to
    #: roughly match the real checkpoint each adapter stands in for.
    cost_mb: float = 10.0

    def __init__(self) -> None:
        self._loaded = False

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    @abstractmethod
    def load(self) -> None:
        """One-time setup (fit a vectorizer, compile regexes, etc.)."""

    @abstractmethod
    def run(self, **kwargs: Any) -> Any:
        """Executes the adapter's task. Keyword arguments vary by task
        type -- see encoder.py / reranker.py / extractor.py / generator.py
        for what each concretely expects."""
