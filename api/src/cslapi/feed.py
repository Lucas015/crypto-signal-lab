"""Live market feed and fan-out hub.

Coinbase's public WebSocket needs no API key for market data. One upstream
connection is shared by every browser client — connecting per client would multiply
load on the exchange for no benefit and get the service throttled.

## What "live" honestly means here

The models in `csl` run on **bars**. A daily-bar strategy emits one signal per day,
and no amount of streaming changes that. So this feed does not pretend to stream
signals. It streams:

* **price**, on every throttled tick, and
* **indicators recomputed against the in-progress bar** — so a UI can show the
  market approaching or retreating from a crossover continuously.

The signal itself is attached to each message stamped with the bar it came from, so
a reader can see that it is not moving. That distinction is the difference between a
live dashboard and a misleading one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Iterable
from datetime import UTC, datetime

import pandas as pd
import websockets

from csl.features import build_features
from cslapi.config import Settings

logger = logging.getLogger("cslapi.feed")


class Hub:
    """Fan-out to subscribed clients, one asyncio.Queue each.

    Queues are bounded and drop-oldest. A browser on a slow connection must not be
    able to grow the server's memory without bound, and for a price ticker the newest
    value is the only one that matters — a backlog of stale prices has no value to
    deliver.
    """

    def __init__(self, queue_size: int = 8) -> None:
        self.queue_size = queue_size
        self._subscribers: dict[str, set[asyncio.Queue]] = {}
        self._lock = asyncio.Lock()

    async def subscribe(self, product: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=self.queue_size)
        async with self._lock:
            self._subscribers.setdefault(product, set()).add(queue)
        return queue

    async def unsubscribe(self, product: str, queue: asyncio.Queue) -> None:
        async with self._lock:
            subs = self._subscribers.get(product)
            if subs:
                subs.discard(queue)
                if not subs:
                    self._subscribers.pop(product, None)

    async def publish(self, product: str, message: dict) -> None:
        async with self._lock:
            queues = list(self._subscribers.get(product, ()))
        for queue in queues:
            if queue.full():
                # Drop the oldest to make room; a stale tick is worthless.
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(message)

    def subscriber_count(self, product: str | None = None) -> int:
        if product is not None:
            return len(self._subscribers.get(product, ()))
        return sum(len(s) for s in self._subscribers.values())

    @property
    def products(self) -> list[str]:
        return list(self._subscribers)


class LiveFeed:
    """Maintains one upstream Coinbase connection and republishes through a Hub."""

    def __init__(self, settings: Settings, hub: Hub) -> None:
        self.settings = settings
        self.hub = hub
        self.connected = False
        self._task: asyncio.Task | None = None
        #: Recent completed bars per product, for live feature recomputation.
        self._history: dict[str, pd.DataFrame] = {}
        #: Last signal seen per product, echoed on every tick with its bar stamp.
        self._signal: dict[str, tuple[float, datetime]] = {}
        self._last_emit: dict[str, float] = {}

    # -- lifecycle --------------------------------------------------------

    async def start(self, products: Iterable[str]) -> None:
        if not self.settings.enable_live_feed:
            logger.info("live feed disabled by configuration")
            return
        self._task = asyncio.create_task(self._run(list(products)), name="csl-live-feed")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        self.connected = False

    # -- state fed in from the engine -------------------------------------

    def set_history(self, product: str, frame: pd.DataFrame) -> None:
        """Seed the completed bars used to recompute indicators against live price."""
        self._history[product] = frame.tail(self.settings.live_history_bars).copy()

    def set_signal(self, product: str, position: float, as_of: datetime) -> None:
        self._signal[product] = (position, as_of)

    # -- upstream ---------------------------------------------------------

    async def _run(self, products: list[str]) -> None:
        """Connect, subscribe, and reconnect forever with a fixed backoff."""
        while True:
            try:
                async with websockets.connect(
                    self.settings.coinbase_ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                ) as ws:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "subscribe",
                                "product_ids": products,
                                "channels": ["ticker"],
                            }
                        )
                    )
                    self.connected = True
                    logger.info("live feed connected: %s", ", ".join(products))
                    async for raw in ws:
                        await self._handle(raw)
            except asyncio.CancelledError:
                logger.info("live feed stopping")
                raise
            except Exception as exc:  # noqa: BLE001 - must survive any upstream fault
                # A feed outage degrades the dashboard; it must never take down the
                # REST API, so every failure is logged and retried.
                logger.warning("live feed error (%s), reconnecting", exc)
            finally:
                self.connected = False
            await asyncio.sleep(self.settings.feed_reconnect_seconds)

    async def _handle(self, raw: str | bytes) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if msg.get("type") != "ticker" or "price" not in msg:
            return

        product = msg.get("product_id")
        if not product or self.hub.subscriber_count(product) == 0:
            return  # nobody is listening; skip the recompute entirely

        loop = asyncio.get_running_loop()
        now = loop.time()
        if now - self._last_emit.get(product, 0.0) < self.settings.stream_throttle_seconds:
            return
        self._last_emit[product] = now

        try:
            price = float(msg["price"])
        except (TypeError, ValueError):
            return

        payload = self._build_tick(product, price, msg)
        await self.hub.publish(product, payload)

    def _build_tick(self, product: str, price: float, msg: dict) -> dict:
        indicators = self._live_indicators(product, price)
        signal = self._signal.get(product)

        change = None
        try:
            open_24h = float(msg.get("open_24h", 0) or 0)
            if open_24h > 0:
                change = (price / open_24h - 1.0) * 100.0
        except (TypeError, ValueError):
            change = None

        return {
            "type": "tick",
            "product": product,
            "price": price,
            "timestamp": datetime.now(UTC).isoformat(),
            "change_24h_pct": change,
            "indicators": indicators,
            "signal_position": signal[0] if signal else None,
            "signal_as_of": signal[1].isoformat() if signal else None,
        }

    def _live_indicators(self, product: str, price: float) -> dict[str, float]:
        """Recompute a few features with the in-progress bar carrying the live price.

        The current bar is replaced rather than appended when its timestamp already
        exists — appending would double-count today and shift every rolling window
        by one, which shows up as a small persistent bias rather than an obvious bug.
        """
        history = self._history.get(product)
        if history is None or history.empty:
            return {}

        frame = history.copy()
        last_ts = frame.index[-1]
        row = frame.iloc[-1]
        provisional = {
            "open": row.open,
            "high": max(row.high, price),
            "low": min(row.low, price),
            "close": price,
            "volume": row.volume,
        }
        frame.loc[last_ts] = provisional

        try:
            features = build_features(frame, dropna=False)
        except (ValueError, KeyError):  # pragma: no cover - defensive
            return {}

        wanted = ("sma_gap_10_60", "rsi_14", "ema_ratio_10_30", "vol_30", "bb_pos_20")
        latest = features.iloc[-1]
        return {
            k: float(latest[k])
            for k in wanted
            if k in features.columns and pd.notna(latest[k])
        }
