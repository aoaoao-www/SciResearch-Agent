"""Tiny async retry with exponential backoff, for flaky external calls (rerank, etc.).

The OpenAI SDK already retries chat/embedding calls internally; this is for the raw httpx
calls (the reranker) that have no built-in retry. Keep it dependency-free and obvious.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 0.4,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """Call ``fn`` up to ``attempts`` times, sleeping ``base_delay * 2**i`` between tries.

    Returns the first success; re-raises the LAST exception if every attempt fails. The caller
    decides what to do with that (e.g. fall back to a degraded path).
    """
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return await fn()
        except exceptions as e:
            last = e
            if i + 1 < attempts:
                await asyncio.sleep(base_delay * (2**i))
    assert last is not None  # attempts >= 1, so we tried at least once
    raise last
