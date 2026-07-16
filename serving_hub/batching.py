"""Cost-aware dynamic batching.

Serving stacks that pad every request in a batch to one global max length
waste GPU/CPU cycles whenever a batch mixes short and long inputs. This
scheduler buckets incoming requests by a caller-supplied "cost" (here:
character length) and only groups requests from the *same* bucket into a
batch -- so a run of short requests never gets dragged up to the length of
one long outlier that happened to arrive at the same time.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List


def cost_bucket(cost: int, bucket_width: int = 32) -> int:
    """Buckets a raw cost (e.g. character length) into a coarse group so
    requests of *similar* size batch together instead of requiring an exact
    match."""
    return cost // bucket_width


@dataclass
class _PendingItem:
    payload: Any
    cost: int
    future: "asyncio.Future[Any]"


class CostAwareBatcher:
    def __init__(
        self,
        batch_fn: Callable[[List[Any]], Awaitable[List[Any]]],
        max_batch_size: int = 8,
        max_wait_seconds: float = 0.02,
        bucket_width: int = 32,
    ) -> None:
        """`batch_fn` receives a list of payloads (all from the same cost
        bucket) and must return a same-length list of results, one per
        payload, in the same order."""
        self.batch_fn = batch_fn
        self.max_batch_size = max_batch_size
        self.max_wait_seconds = max_wait_seconds
        self.bucket_width = bucket_width
        self._queues: Dict[int, List[_PendingItem]] = {}
        self._flush_tasks: Dict[int, "asyncio.Task[None]"] = {}
        self.batches_run: List[int] = []  # sizes of batches actually executed -- inspected by tests

    async def submit(self, payload: Any, cost: int) -> Any:
        loop = asyncio.get_event_loop()
        future: "asyncio.Future[Any]" = loop.create_future()
        bucket = cost_bucket(cost, self.bucket_width)
        item = _PendingItem(payload=payload, cost=cost, future=future)
        queue = self._queues.setdefault(bucket, [])
        queue.append(item)

        if len(queue) >= self.max_batch_size:
            await self._flush(bucket)
        elif bucket not in self._flush_tasks or self._flush_tasks[bucket].done():
            self._flush_tasks[bucket] = asyncio.ensure_future(self._flush_after_delay(bucket))

        return await future

    async def _flush_after_delay(self, bucket: int) -> None:
        await asyncio.sleep(self.max_wait_seconds)
        await self._flush(bucket)

    async def _flush(self, bucket: int) -> None:
        queue = self._queues.get(bucket)
        if not queue:
            return
        items, self._queues[bucket] = queue, []
        self.batches_run.append(len(items))
        try:
            results = await self.batch_fn([i.payload for i in items])
            for item, result in zip(items, results):
                if not item.future.done():
                    item.future.set_result(result)
        except Exception as exc:  # pragma: no cover - defensive
            for item in items:
                if not item.future.done():
                    item.future.set_exception(exc)
