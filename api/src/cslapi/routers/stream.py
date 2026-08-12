"""The live WebSocket endpoint."""

from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from cslapi.engine import EngineError

logger = logging.getLogger("cslapi.stream")

router = APIRouter(tags=["stream"])

#: Seconds without upstream traffic before sending a keepalive. Idle crypto markets
#: are rare but proxies still time out silent connections.
_KEEPALIVE_SECONDS = 25.0


@router.websocket("/ws/stream")
async def stream(
    websocket: WebSocket,
    product: str | None = Query(default=None),
    strategy: str = Query(default="rf_direction"),
) -> None:
    """Push price ticks with indicators recomputed against the in-progress bar.

    Message shapes are `schemas.TickUpdate` and `schemas.StreamError`, plus one
    `snapshot` on connect so a fresh client has something to render immediately
    instead of waiting for the first trade.

    **The signal is sent once, in the snapshot, and does not move with price.** It
    is the position from the last completed bar, stamped with `signal_as_of`. Ticks
    carry only market-wide data — price and indicators — because a tick fans out to
    every subscriber of a product regardless of which strategy they asked for, and
    a per-strategy value on that stream would reach the wrong clients.
    """
    app = websocket.app
    settings = app.state.settings
    engine = app.state.engine
    hub = app.state.hub
    feed = app.state.feed

    product = product or settings.default_product
    if product not in settings.allowed_products:
        # Reject before accepting: policy violation, not a runtime error.
        await websocket.close(code=1008, reason=f"product {product!r} is not served")
        return

    await websocket.accept()
    queue = await hub.subscribe(product)

    try:
        await _send_snapshot(websocket, engine, feed, product, settings.default_interval, strategy)

        while True:
            try:
                message = await asyncio.wait_for(queue.get(), timeout=_KEEPALIVE_SECONDS)
            except TimeoutError:
                # No trades, or the feed is down. Ping so intermediaries keep the
                # connection open, and let the client see the feed's real state.
                await websocket.send_json(
                    {"type": "heartbeat", "feed_connected": feed.connected}
                )
                continue
            await websocket.send_json(message)

    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - one client must not affect others
        logger.warning("stream error for %s: %s", product, exc)
    finally:
        await hub.unsubscribe(product, queue)
        if websocket.client_state is WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await websocket.close()


async def _send_snapshot(
    websocket: WebSocket,
    engine,
    feed,
    product: str,
    interval: str,
    strategy: str,
) -> None:
    """Send the current signal and last close on connect.

    Best-effort: a cold cache makes this a multi-second fit, and a failure here
    should still leave the client attached to the tick stream rather than dropping
    the connection over a snapshot.
    """
    # Seed the feed's bar history for this product before anything else. Startup only
    # warms the default product, so without this the live indicator recompute returns
    # nothing for every other market and the meter falls back to the static per-bar
    # value while still claiming to update live. `bars` is cached, so this is cheap
    # after the first subscriber.
    try:
        feed.set_history(product, await engine.bars(product, interval))
    except Exception as exc:  # noqa: BLE001 - indicators are a nicety, the stream is not
        logger.warning("could not seed live history for %s: %s", product, exc)

    try:
        signal = await engine.latest_signal(product, interval, strategy)
    except EngineError as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        return
    except Exception as exc:  # noqa: BLE001
        logger.warning("snapshot failed for %s: %s", product, exc)
        await websocket.send_json({"type": "error", "message": "snapshot unavailable"})
        return

    await websocket.send_json(
        {
            "type": "snapshot",
            "product": product,
            "strategy": signal.strategy,
            "signal_position": signal.position,
            "signal_as_of": signal.as_of.isoformat(),
            "bar_age_hours": signal.bar_age_hours,
            "sma_gap": signal.sma_gap,
            "probability": signal.probability,
            "feed_connected": feed.connected,
            "disclaimer": signal.disclaimer,
        }
    )
