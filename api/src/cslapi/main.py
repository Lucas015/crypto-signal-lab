"""App factory and lifespan.

`create_app` takes optional settings and data source so tests can build a fully
wired service against synthetic bars with no network and no module globals.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from cslapi import CORE_VERSION, __version__
from cslapi.config import Settings, get_settings
from cslapi.datasource import DataSource, build_source
from cslapi.engine import (
    EngineError,
    InsufficientData,
    ProductNotAllowed,
    SignalEngine,
    UnknownStrategy,
)
from cslapi.feed import Hub, LiveFeed
from cslapi.routers import analysis, market, meta, stream

logger = logging.getLogger("cslapi")

DESCRIPTION = """
A research API over the `csl` harness — leakage-free crypto signal evaluation.

**What the numbers here are.** Backtests are purged walk-forward, out-of-sample only,
with a mandatory one-bar execution lag and trading costs charged by default. The
`/api/diagnostics` endpoint reports whether a strategy's feature/label construction
leaks; try `strategy=rf_leaky_demo` to watch it fail on purpose.

**What "live" means.** The models run on bars, so a daily strategy produces one
signal per day. The WebSocket streams price and indicators recomputed against the
in-progress bar; the signal it echoes is stamped with the bar it came from and does
not move in between.

Research and educational software. Nothing served here is financial advice.
"""


def create_app(
    settings: Settings | None = None,
    source: DataSource | None = None,
) -> FastAPI:
    """Build the application."""
    settings = settings or get_settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.hub = Hub()
        app.state.feed = LiveFeed(settings, app.state.hub)
        app.state.engine = SignalEngine(settings, source or build_source(settings))

        await app.state.feed.start(settings.allowed_products)
        # Warm in the background. Fetching candles hits the network and fitting takes
        # seconds; doing either inline would mean the service fails its own readiness
        # check while starting up.
        warmup = asyncio.create_task(_warm(app), name="csl-warmup")

        try:
            yield
        finally:
            warmup.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await warmup
            await app.state.feed.stop()

    app = FastAPI(
        title="crypto-signal-lab API",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    for router in (meta.router, market.router, analysis.router, stream.router):
        app.include_router(router)

    _install_error_handlers(app)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": "crypto-signal-lab",
            "api_version": __version__,
            "core_version": CORE_VERSION,
            "docs": "/docs",
            "disclaimer": "Research software. Not financial advice.",
        }

    return app


def _install_error_handlers(app: FastAPI) -> None:
    """Map engine errors to status codes a client can act on.

    Distinguishing these matters: a 404 for an unknown strategy is the caller's
    mistake to fix, while a 503 for insufficient data means retry later.
    """

    @app.exception_handler(UnknownStrategy)
    async def _unknown_strategy(_: Request, exc: UnknownStrategy) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ProductNotAllowed)
    async def _bad_product(_: Request, exc: ProductNotAllowed) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(InsufficientData)
    async def _no_data(_: Request, exc: InsufficientData) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "retryable": True},
        )

    @app.exception_handler(EngineError)
    async def _engine_error(_: Request, exc: EngineError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})


async def _warm(app: FastAPI) -> None:
    """Preload candles and seed the feed's history for the default product.

    Without this, the first browser to connect waits on a cold fetch *and* a cold
    fit, and the live indicators stay empty until something else populates history.
    """
    settings: Settings = app.state.settings
    engine: SignalEngine = app.state.engine
    feed: LiveFeed = app.state.feed

    try:
        frame = await engine.bars(settings.default_product, settings.default_interval)
        feed.set_history(settings.default_product, frame)
        logger.info(
            "warmed %s %s: %d bars", settings.default_product, settings.default_interval, len(frame)
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - startup must not fail on a cold cache
        logger.warning("warmup skipped: %s", exc)


app = create_app()
