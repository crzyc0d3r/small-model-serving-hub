import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serving_hub.adapters.base import ModelAdapter
from serving_hub.registry import ModelRegistry


class _FakeAdapter(ModelAdapter):
    cost_mb = 50.0

    def load(self):
        return

    def run(self, **kwargs):
        return kwargs


def test_registry_loads_lazily():
    registry = ModelRegistry(factories={"a": _FakeAdapter}, memory_budget_mb=200)
    assert registry.resident_models == []
    registry.get("a")
    assert registry.resident_models == ["a"]


def test_registry_evicts_lru_under_budget_pressure():
    registry = ModelRegistry(
        factories={"a": _FakeAdapter, "b": _FakeAdapter, "c": _FakeAdapter},
        memory_budget_mb=120,  # room for ~2 models at 50MB each
    )
    registry.get("a")
    registry.get("b")
    registry.get("c")  # should evict "a" (least recently used)
    assert "a" not in registry.resident_models
    assert registry.evictions == ["a"]


def test_registry_updates_last_used_on_access():
    registry = ModelRegistry(
        factories={"a": _FakeAdapter, "b": _FakeAdapter, "c": _FakeAdapter},
        memory_budget_mb=120,
    )
    registry.get("a")
    registry.get("b")
    registry.get("a")  # touch "a" again so "b" becomes the LRU one
    registry.get("c")  # should evict "b" now, not "a"
    assert "b" not in registry.resident_models
    assert "a" in registry.resident_models
