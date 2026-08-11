"""Service metadata: health, the strategy registry, the feature dictionary."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends

from csl.features import FEATURE_SPEC
from cslapi import CORE_VERSION, __version__
from cslapi.config import Settings
from cslapi.deps import get_engine, get_feed, get_settings
from cslapi.engine import SignalEngine
from cslapi.feed import LiveFeed
from cslapi.schemas import Health, StrategyInfo

router = APIRouter(tags=["meta"])

_STARTED = time.monotonic()


@router.get("/health", response_model=Health)
async def health(
    settings: Settings = Depends(get_settings),
    feed: LiveFeed = Depends(get_feed),
) -> Health:
    """Liveness and dependency status.

    Reports the feed separately from overall status: a dropped upstream WebSocket
    degrades the dashboard but leaves every REST endpoint working, so it must not
    make the service look down to a load balancer.
    """
    return Health(
        api_version=__version__,
        core_version=CORE_VERSION,
        uptime_seconds=round(time.monotonic() - _STARTED, 3),
        live_feed_enabled=settings.enable_live_feed,
        live_feed_connected=feed.connected,
    )


@router.get("/api/strategies", response_model=list[StrategyInfo], tags=["catalogue"])
async def strategies(engine: SignalEngine = Depends(get_engine)) -> list[StrategyInfo]:
    """Every registered strategy, with its hyperparameters.

    `leaks_by_design` marks the deliberately broken demonstration baseline so a UI
    can label it rather than offering it as a real candidate.
    """
    return engine.strategies()


@router.get("/api/features", response_model=dict[str, str], tags=["catalogue"])
async def features() -> dict[str, str]:
    """The feature dictionary: column name to plain-English description.

    Served from `csl.features.FEATURE_SPEC`, the same constant the builder is written
    against, so the documentation cannot drift from what is computed.
    """
    return dict(FEATURE_SPEC)


@router.get("/api/products", response_model=list[str], tags=["catalogue"])
async def products(settings: Settings = Depends(get_settings)) -> list[str]:
    """Products this service will serve — an allow-list, not a suggestion."""
    return list(settings.allowed_products)
