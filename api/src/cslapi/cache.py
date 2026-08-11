"""A TTL cache with per-key locking.

The locking is the point, not the caching. Fitting a strategy takes seconds, and a
single-page front end opening three charts at once fires three identical cold
requests. Without a per-key lock all three compute the same result concurrently,
tripling the CPU cost and the latency of every one of them.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Cached(Generic[T]):
    """A value with the time it was computed, on both clocks.

    Two stamps, because they answer different questions and neither substitutes for
    the other:

    * ``created_at`` is monotonic and drives TTL expiry, so a system clock
      adjustment cannot make an entry look arbitrarily fresh or stale.
    * ``created_wall`` is wall-clock and is what responses report.

    Deriving one from the other at read time — ``time.time() - age()`` — looks
    equivalent but samples two clocks at two instants, so it returns a slightly
    different answer on every call. A ``computed_at`` that drifts by microseconds
    between reads of the same cached entry defeats its own purpose.
    """

    value: T
    created_at: float
    created_wall: float

    def age(self, now: float | None = None) -> float:
        return (now if now is not None else time.monotonic()) - self.created_at


class TTLCache(Generic[T]):
    """Async cache keyed by an arbitrary hashable, with single-flight semantics."""

    def __init__(self, ttl_seconds: float, max_entries: int = 128) -> None:
        if ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}")
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._entries: dict[Any, Cached[T]] = {}
        self._locks: dict[Any, asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    async def get_or_compute(
        self, key: Any, factory: Callable[[], Awaitable[T]]
    ) -> tuple[T, bool, float]:
        """Return ``(value, was_cached, created_at_wall_clock)``.

        A cache miss computes under a per-key lock; concurrent callers for the same
        key wait and then read the value the winner stored, rather than each doing
        the work.
        """
        hit = self._live(key)
        if hit is not None:
            return hit.value, True, hit.created_wall

        async with self._guard:
            lock = self._locks.setdefault(key, asyncio.Lock())

        async with lock:
            # Re-check: another coroutine may have populated it while we queued.
            hit = self._live(key)
            if hit is not None:
                return hit.value, True, hit.created_wall

            value = await factory()
            entry = Cached(
                value=value, created_at=time.monotonic(), created_wall=time.time()
            )
            self._entries[key] = entry
            self._evict()
            return value, False, entry.created_wall

    def _live(self, key: Any) -> Cached[T] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.age() > self.ttl:
            self._entries.pop(key, None)
            return None
        return entry

    def _evict(self) -> None:
        """Drop expired entries, then the oldest if still over the cap."""
        for key, entry in list(self._entries.items()):
            if entry.age() > self.ttl:
                self._entries.pop(key, None)
                self._locks.pop(key, None)
        while len(self._entries) > self.max_entries:
            oldest = min(self._entries, key=lambda k: self._entries[k].created_at)
            self._entries.pop(oldest, None)
            self._locks.pop(oldest, None)

    def clear(self) -> None:
        self._entries.clear()
        self._locks.clear()

    def __len__(self) -> int:
        return len(self._entries)
