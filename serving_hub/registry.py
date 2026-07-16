"""Loads model adapters on first use and evicts the least-recently-used one
when the configured memory budget would otherwise be exceeded -- mirroring
how a shared inference server keeps many small models "warm" without
needing one GPU/process per model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Union

from .adapters.base import ModelAdapter

Factory = Union[Callable[[], ModelAdapter], "type[ModelAdapter]"]


@dataclass
class _Entry:
    adapter: ModelAdapter
    last_used: float = field(default_factory=time.monotonic)


class ModelRegistry:
    def __init__(self, factories: dict[str, Factory], memory_budget_mb: float = 200.0) -> None:
        """`factories` maps model_id -> a zero-arg callable/class producing
        a ModelAdapter. `memory_budget_mb` is the *simulated* GPU/RAM
        budget this registry stays under -- deliberately small by default
        so the LRU eviction path is easy to exercise and test.
        """
        self._factories = factories
        self._loaded: dict[str, _Entry] = {}
        self.memory_budget_mb = memory_budget_mb
        self.evictions: list[str] = []  # audit trail -- inspected by tests and the README demo

    def _instantiate(self, model_id: str) -> ModelAdapter:
        factory = self._factories[model_id]
        adapter = factory() if isinstance(factory, type) else factory()
        adapter.ensure_loaded()
        return adapter

    def _current_usage_mb(self) -> float:
        return sum(e.adapter.cost_mb for e in self._loaded.values())

    def _evict_until_fits(self, incoming_cost_mb: float) -> None:
        while self._loaded and self._current_usage_mb() + incoming_cost_mb > self.memory_budget_mb:
            lru_id = min(self._loaded, key=lambda k: self._loaded[k].last_used)
            del self._loaded[lru_id]
            self.evictions.append(lru_id)

    def get(self, model_id: str) -> ModelAdapter:
        if model_id not in self._factories:
            raise KeyError(f"no such model_id registered: {model_id!r}")

        if model_id in self._loaded:
            entry = self._loaded[model_id]
            entry.last_used = time.monotonic()
            return entry.adapter

        adapter = self._instantiate(model_id)
        self._evict_until_fits(adapter.cost_mb)
        self._loaded[model_id] = _Entry(adapter=adapter)
        return adapter

    @property
    def resident_models(self) -> list[str]:
        return list(self._loaded)
