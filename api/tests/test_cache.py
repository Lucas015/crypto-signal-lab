"""TTLCache tests. The single-flight guarantee is the one that matters."""

from __future__ import annotations

import asyncio

import pytest

from cslapi.cache import TTLCache


async def test_computes_once_then_serves_from_cache():
    calls = 0
    cache: TTLCache[int] = TTLCache(ttl_seconds=60)

    async def factory() -> int:
        nonlocal calls
        calls += 1
        return 42

    v1, cached1, _ = await cache.get_or_compute("k", factory)
    v2, cached2, _ = await cache.get_or_compute("k", factory)

    assert (v1, v2) == (42, 42)
    assert cached1 is False
    assert cached2 is True
    assert calls == 1


async def test_concurrent_misses_compute_only_once():
    """The reason this class exists.

    A single-page front end opening three charts fires three identical cold
    requests. Without per-key locking all three run the same multi-second fit.
    """
    calls = 0
    cache: TTLCache[str] = TTLCache(ttl_seconds=60)

    async def slow() -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return "done"

    results = await asyncio.gather(*(cache.get_or_compute("same", slow) for _ in range(8)))

    assert calls == 1
    assert all(r[0] == "done" for r in results)
    # Exactly one caller did the work; the rest waited and read what it stored.
    assert sum(1 for r in results if r[1] is False) == 1


async def test_distinct_keys_do_not_block_each_other():
    cache: TTLCache[str] = TTLCache(ttl_seconds=60)
    started = asyncio.Event()

    async def blocker() -> str:
        started.set()
        await asyncio.sleep(0.2)
        return "slow"

    async def quick() -> str:
        return "fast"

    task = asyncio.create_task(cache.get_or_compute("a", blocker))
    await started.wait()
    value, _, _ = await asyncio.wait_for(cache.get_or_compute("b", quick), timeout=0.1)
    assert value == "fast"
    await task


async def test_entry_expires():
    calls = 0
    cache: TTLCache[int] = TTLCache(ttl_seconds=0.05)

    async def factory() -> int:
        nonlocal calls
        calls += 1
        return calls

    await cache.get_or_compute("k", factory)
    await asyncio.sleep(0.08)
    value, cached, _ = await cache.get_or_compute("k", factory)

    assert cached is False
    assert value == 2


async def test_eviction_respects_the_cap():
    cache: TTLCache[int] = TTLCache(ttl_seconds=60, max_entries=3)
    for i in range(6):
        await cache.get_or_compute(i, lambda i=i: _const(i))
    assert len(cache) <= 3


async def test_created_at_is_wall_clock_and_bit_stable():
    """Responses report when a result was computed, and that must be *identical*
    across reads — not merely close.

    Deriving it as `time.time() - age()` samples two clocks at two instants and
    drifts by microseconds per call, which is enough to make a `computed_at` field
    differ between two reads of the same cached entry. Exact equality is the
    assertion; a tolerance here would hide the bug it exists to catch.
    """
    import time

    cache: TTLCache[int] = TTLCache(ttl_seconds=60)
    _, _, first = await cache.get_or_compute("k", lambda: _const(1))
    assert abs(first - time.time()) < 2.0

    await asyncio.sleep(0.05)
    reads = [(await cache.get_or_compute("k", lambda: _const(1)))[2] for _ in range(5)]

    assert all(r == first for r in reads), f"computed_at drifted: {reads}"


def test_ttl_must_be_positive():
    with pytest.raises(ValueError, match="ttl_seconds"):
        TTLCache(ttl_seconds=0)


async def _const(v: int) -> int:
    return v
