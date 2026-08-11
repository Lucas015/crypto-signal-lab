"""Candles and the current signal."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from cslapi.config import Settings
from cslapi.deps import get_engine, get_feed, get_settings
from cslapi.engine import SignalEngine
from cslapi.feed import LiveFeed
from cslapi.schemas import CandleSeries, SignalResponse

router = APIRouter(prefix="/api", tags=["market"])


@router.get("/candles", response_model=CandleSeries)
async def candles(
    product: str | None = Query(default=None, description="e.g. BTC-USD"),
    interval: str = Query(default="1d", pattern="^(15m|1h|4h|1d)$"),
    limit: int = Query(default=500, ge=10, le=5000),
    engine: SignalEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> CandleSeries:
    """OHLCV bars for charting, most recent `limit` bars."""
    return await engine.candles(product or settings.default_product, interval, limit)


@router.get("/signal", response_model=SignalResponse)
async def signal(
    product: str | None = Query(default=None),
    interval: str = Query(default="1d", pattern="^(15m|1h|4h|1d)$"),
    strategy: str = Query(default="rf_direction"),
    engine: SignalEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
    feed: LiveFeed = Depends(get_feed),
) -> SignalResponse:
    """The current target position, from the most recently completed bar.

    Read `as_of` and `bar_age_hours` before acting on `position`. On daily data this
    signal is a statement about yesterday's close, and it will not change until the
    next bar completes no matter how much the price moves in between. `sma_gap` is
    the field that tracks the market continuously.
    """
    product = product or settings.default_product
    response = await engine.latest_signal(product, interval, strategy)

    # Hand the fresh signal to the feed so streamed ticks can echo it with the bar
    # stamp it belongs to, rather than the stream inventing one.
    feed.set_signal(product, response.position, response.as_of)
    return response
