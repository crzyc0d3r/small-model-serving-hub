"""A single shared inference server that hosts several small, task-specific
models behind one process -- with lazy loading, LRU eviction under a
memory budget, and cost-aware dynamic batching in front of every model."""
