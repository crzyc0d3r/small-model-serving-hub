import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serving_hub.batching import CostAwareBatcher, cost_bucket


def test_cost_bucket_groups_similar_sizes():
    assert cost_bucket(10, bucket_width=32) == cost_bucket(20, bucket_width=32)
    assert cost_bucket(10, bucket_width=32) != cost_bucket(100, bucket_width=32)


def test_batcher_flushes_on_max_batch_size():
    async def _run():
        async def batch_fn(payloads):
            return [p * 2 for p in payloads]

        batcher = CostAwareBatcher(batch_fn, max_batch_size=2, max_wait_seconds=5)
        results = await asyncio.gather(
            batcher.submit(1, cost=10),
            batcher.submit(2, cost=10),
        )
        assert results == [2, 4]
        assert batcher.batches_run == [2]

    asyncio.run(_run())


def test_batcher_flushes_on_timeout():
    async def _run():
        async def batch_fn(payloads):
            return [p * 2 for p in payloads]

        batcher = CostAwareBatcher(batch_fn, max_batch_size=8, max_wait_seconds=0.05)
        result = await batcher.submit(5, cost=10)
        assert result == 10
        assert batcher.batches_run == [1]

    asyncio.run(_run())


def test_batcher_separates_different_cost_buckets():
    async def _run():
        seen_batches = []

        async def batch_fn(payloads):
            seen_batches.append(list(payloads))
            return payloads

        batcher = CostAwareBatcher(batch_fn, max_batch_size=8, max_wait_seconds=0.05, bucket_width=32)
        await asyncio.gather(
            batcher.submit("short", cost=5),
            batcher.submit("also-short", cost=8),
            batcher.submit("a much longer piece of text here", cost=200),
        )
        assert len(seen_batches) == 2  # short-cost bucket and long-cost bucket, flushed separately

    asyncio.run(_run())
