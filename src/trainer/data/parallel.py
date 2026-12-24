# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

MAX_WORKERS = 16

def default_workers_numbers(count: int | None = None) -> int:
    workers = min(MAX_WORKERS, max(1, (os.cpu_count() or 1) - 1))
    return workers if count is None else max(1, min(workers, int(count)))


def map_ordered(fn: Callable[[T], R], items: Iterable[T], *,
                workers: int | None = None, lookahead: int = 2,
                chunk_size: int = 1) -> Iterator[R]:
    """Yield ``fn(item)`` for every item, in order, computed on a thread pool.

    At most ``workers * lookahead`` chunked tasks are in flight; an exception from
    ``fn`` surfaces on the item that raised, as in the equivalent list comprehension.
    """
    items = list(items)
    if workers is None:
        workers = default_workers_numbers(len(items))
    if workers <= 1 or len(items) <= 1:
        yield from map(fn, items)
        return

    step = max(1, int(chunk_size))
    if step == 1:
        limit = max(1, workers * max(1, lookahead))
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="dataload") as pool:
            pending: deque[Future[R]] = deque()
            for item in items:
                pending.append(pool.submit(fn, item))
                if len(pending) >= limit:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        return

    def _run_chunk(chunk: list[T]) -> list[tuple[bool, R | Exception]]:
        out: list[tuple[bool, R | Exception]] = []
        for item in chunk:
            try:
                out.append((True, fn(item)))
            except Exception as exc:  # noqa: BLE001
                out.append((False, exc))
                break
        return out

    limit = max(1, workers * max(1, lookahead))
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="dataload") as pool:
        pending_chunks: deque[Future[list[tuple[bool, R | Exception]]]] = deque()
        for start in range(0, len(items), step):
            pending_chunks.append(pool.submit(_run_chunk, items[start : start + step]))
            if len(pending_chunks) >= limit:
                for ok, payload in pending_chunks.popleft().result():
                    if not ok:
                        assert isinstance(payload, Exception)
                        raise payload
                    yield payload  # type: ignore[misc]
        while pending_chunks:
            for ok, payload in pending_chunks.popleft().result():
                if not ok:
                    assert isinstance(payload, Exception)
                    raise payload
                yield payload  # type: ignore[misc]
