"""WebSocket and feed tests.

No upstream connection is made — the Hub is driven directly and the LiveFeed's
message handling is tested against captured Coinbase payloads. That keeps the suite
offline while still covering the parsing and throttling logic that would otherwise
only be exercised in production.
"""

from __future__ import annotations

import json

import pytest

from csl.data import synthetic_ohlcv
from cslapi.config import Settings
from cslapi.feed import Hub, LiveFeed

# --- endpoint -------------------------------------------------------------


def test_stream_sends_a_snapshot_on_connect(client):
    with client.websocket_connect("/ws/stream?product=BTC-USD&strategy=sma_crossover") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "snapshot"
    assert msg["product"] == "BTC-USD"
    assert msg["signal_position"] in {0.0, 1.0}
    assert msg["signal_as_of"]
    assert "not financial advice" in msg["disclaimer"].lower()


def test_stream_snapshot_marks_the_feed_as_down_when_disabled(client):
    """The client must be able to tell "no trades yet" from "feed is broken"."""
    with client.websocket_connect("/ws/stream?product=BTC-USD&strategy=sma_crossover") as ws:
        assert ws.receive_json()["feed_connected"] is False


def test_stream_rejects_a_product_that_is_not_served(client):
    from starlette.websockets import WebSocketDisconnect

    with (
        pytest.raises(WebSocketDisconnect) as exc,
        client.websocket_connect("/ws/stream?product=DOGE-USD") as ws,
    ):
        ws.receive_json()
    assert exc.value.code == 1008


def test_stream_forwards_published_ticks(client):
    """A tick placed on the hub reaches an attached client."""
    with client.websocket_connect("/ws/stream?product=BTC-USD&strategy=sma_crossover") as ws:
        assert ws.receive_json()["type"] == "snapshot"

        hub: Hub = client.app.state.hub
        payload = {"type": "tick", "product": "BTC-USD", "price": 61234.5}
        # The test runs on a worker thread; the app's event loop lives behind the
        # TestClient's portal, so the coroutine has to be handed across.
        client.portal.call(hub.publish, "BTC-USD", payload)

        received = ws.receive_json()
    assert received["type"] == "tick"
    assert received["price"] == 61234.5


# --- hub ------------------------------------------------------------------


async def test_hub_fans_out_to_every_subscriber():
    hub = Hub()
    a = await hub.subscribe("BTC-USD")
    b = await hub.subscribe("BTC-USD")
    await hub.publish("BTC-USD", {"price": 1})

    assert a.get_nowait() == {"price": 1}
    assert b.get_nowait() == {"price": 1}


async def test_hub_isolates_products():
    hub = Hub()
    btc = await hub.subscribe("BTC-USD")
    eth = await hub.subscribe("ETH-USD")
    await hub.publish("BTC-USD", {"price": 1})

    assert btc.qsize() == 1
    assert eth.qsize() == 0


async def test_hub_drops_oldest_when_a_client_falls_behind():
    """A slow browser must not be able to grow server memory without bound, and for
    a price ticker only the newest value has any value."""
    hub = Hub(queue_size=2)
    queue = await hub.subscribe("BTC-USD")

    for i in range(6):
        await hub.publish("BTC-USD", {"seq": i})

    assert queue.qsize() == 2
    drained = [queue.get_nowait()["seq"] for _ in range(2)]
    assert drained == [4, 5], "expected the two newest ticks, not the two oldest"


async def test_unsubscribe_removes_the_product_when_empty():
    hub = Hub()
    q = await hub.subscribe("BTC-USD")
    assert hub.subscriber_count("BTC-USD") == 1
    await hub.unsubscribe("BTC-USD", q)
    assert hub.subscriber_count("BTC-USD") == 0
    assert hub.products == []


# --- feed message handling ------------------------------------------------


@pytest.fixture
def feed() -> tuple[LiveFeed, Hub]:
    hub = Hub()
    settings = Settings(
        use_synthetic_data=True, enable_live_feed=False, stream_throttle_seconds=0.0
    )
    f = LiveFeed(settings, hub)
    f.set_history("BTC-USD", synthetic_ohlcv(n=400))
    return f, hub


def _ticker(price: str, product: str = "BTC-USD") -> str:
    return json.dumps(
        {"type": "ticker", "product_id": product, "price": price, "open_24h": "60000"}
    )


async def test_feed_publishes_a_tick_with_live_indicators(feed):
    f, hub = feed
    queue = await hub.subscribe("BTC-USD")

    await f._handle(_ticker("61000.00"))

    msg = queue.get_nowait()
    assert msg["type"] == "tick"
    assert msg["price"] == 61000.0
    # Recomputed against the in-progress bar, so these must be populated.
    assert "sma_gap_10_60" in msg["indicators"]
    assert "rsi_14" in msg["indicators"]
    assert msg["change_24h_pct"] == pytest.approx((61000 / 60000 - 1) * 100)


async def test_indicators_respond_to_price(feed):
    """The whole point of the live recompute: the gap moves even though the model
    has not produced a new signal."""
    f, hub = feed
    queue = await hub.subscribe("BTC-USD")

    await f._handle(_ticker("1000.00"))
    low = queue.get_nowait()["indicators"]["sma_gap_10_60"]
    await f._handle(_ticker("900000.00"))
    high = queue.get_nowait()["indicators"]["sma_gap_10_60"]

    assert high > low


async def test_feed_skips_work_when_nobody_is_listening(feed):
    """Recomputing 22 features per tick for zero subscribers is pure waste."""
    f, hub = feed
    await f._handle(_ticker("61000.00"))  # no subscribers
    assert hub.subscriber_count() == 0

    queue = await hub.subscribe("BTC-USD")
    await f._handle(_ticker("61000.00"))
    assert queue.qsize() == 1


async def test_feed_throttles(feed):
    f, hub = feed
    f.settings.stream_throttle_seconds = 60.0
    queue = await hub.subscribe("BTC-USD")

    await f._handle(_ticker("61000.00"))
    await f._handle(_ticker("61001.00"))
    await f._handle(_ticker("61002.00"))

    assert queue.qsize() == 1, "throttle should collapse a burst into one push"


async def test_feed_ignores_non_ticker_and_malformed_messages(feed):
    f, hub = feed
    queue = await hub.subscribe("BTC-USD")

    await f._handle("not json at all")
    await f._handle(json.dumps({"type": "subscriptions", "channels": []}))
    await f._handle(json.dumps({"type": "ticker", "product_id": "BTC-USD"}))  # no price
    await f._handle(json.dumps({"type": "ticker", "product_id": "BTC-USD", "price": "abc"}))

    assert queue.qsize() == 0


async def test_tick_carries_no_strategy_specific_data(feed):
    """Regression: a tick must contain nothing that depends on a strategy.

    A tick fans out to every subscriber of a product, and different subscribers can
    be watching different strategies. When the feed also carried `signal_position`,
    the last strategy to be requested for that product overwrote it for everyone —
    so an rf_direction viewer was served sma_crossover's position. Price and
    indicators are market-wide and safe; the signal belongs in the per-connection
    snapshot, which knows the strategy.
    """
    f, hub = feed
    queue = await hub.subscribe("BTC-USD")

    await f._handle(_ticker("61000.00"))
    msg = queue.get_nowait()

    assert set(msg) == {
        "type",
        "product",
        "price",
        "timestamp",
        "change_24h_pct",
        "indicators",
    }
    assert not hasattr(f, "_signal"), "per-strategy state must not live on the feed"


def test_snapshot_is_where_the_signal_comes_from(client):
    """And it must be the strategy the client actually asked for."""
    with client.websocket_connect("/ws/stream?product=BTC-USD&strategy=sma_crossover") as ws:
        snapshot = ws.receive_json()
    assert snapshot["type"] == "snapshot"
    assert snapshot["strategy"] == "sma_crossover"
    assert snapshot["signal_position"] in {0.0, 1.0}


async def test_indicators_empty_without_seeded_history():
    """Degrades to an empty dict rather than raising — a tick is still useful."""
    hub = Hub()
    f = LiveFeed(Settings(enable_live_feed=False, stream_throttle_seconds=0.0), hub)
    queue = await hub.subscribe("BTC-USD")

    await f._handle(_ticker("61000.00"))

    assert queue.get_nowait()["indicators"] == {}


async def test_indicators_are_seeded_per_product_not_just_the_default(client):
    """Startup only warms the default product, so a stream for any other market has to
    seed its own history.

    Without this the live recompute returns nothing for ETH and SOL, and the crossover
    meter silently falls back to the static per-bar value while still advertising that it
    updates live. A panel that claims to be live and is not is worse than one that says
    it is waiting.
    """
    feed = client.app.state.feed
    hub = client.app.state.hub

    # Nothing seeded for ETH-USD before anyone subscribes.
    assert "ETH-USD" not in feed._history

    with client.websocket_connect("/ws/stream?product=ETH-USD&strategy=sma_crossover") as ws:
        assert ws.receive_json()["type"] == "snapshot"

        assert "ETH-USD" in feed._history, "the stream did not seed its own product"

        payload = client.portal.call(
            feed._build_tick, "ETH-USD", 2000.0, {"price": "2000.0", "open_24h": "1900"}
        )

    assert payload["indicators"], "live indicators should be computable for ETH-USD"
    assert "sma_gap_10_60" in payload["indicators"]
    assert hub.subscriber_count("ETH-USD") == 0
