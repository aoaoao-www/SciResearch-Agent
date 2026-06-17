import asyncio

import pytest
from sciresearch.infra.retry import retry_async


def test_retry_succeeds_after_transient_failures():
    calls = {"n": 0}

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("transient")
        return "ok"

    out = asyncio.run(retry_async(flaky, attempts=3, base_delay=0.0))
    assert out == "ok"
    assert calls["n"] == 3


def test_retry_reraises_last_after_exhaustion():
    calls = {"n": 0}

    async def always() -> str:
        calls["n"] += 1
        raise KeyError("persistent")

    with pytest.raises(KeyError):
        asyncio.run(retry_async(always, attempts=2, base_delay=0.0))
    assert calls["n"] == 2
