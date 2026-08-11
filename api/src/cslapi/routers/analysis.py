"""Backtests, strategy comparison, and leakage diagnostics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from cslapi.config import Settings
from cslapi.deps import get_engine, get_settings
from cslapi.engine import SignalEngine
from cslapi.schemas import BacktestResponse, ComparisonResponse, LeakageReportOut

router = APIRouter(prefix="/api", tags=["analysis"])


@router.get("/backtest", response_model=BacktestResponse)
async def backtest(
    product: str | None = Query(default=None),
    interval: str = Query(default="1d", pattern="^(15m|1h|4h|1d)$"),
    strategy: str = Query(default="rf_direction"),
    n_splits: int = Query(default=5, ge=2, le=10),
    fee_bps: float = Query(default=10.0, ge=0.0, le=200.0),
    slippage_bps: float = Query(default=5.0, ge=0.0, le=200.0),
    engine: SignalEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> BacktestResponse:
    """Purged walk-forward evaluation with a cost-aware backtest.

    The returned equity curve is out-of-sample only — the union of the test folds —
    so no part of it comes from a period its model trained on.

    `fee_bps` and `slippage_bps` are per side and default to a realistic retail
    tier. Setting both to zero is supported for diagnosing how much of a result costs
    are consuming, but a zero-cost curve is not a result.

    Cached for an hour per parameter combination; daily bars cannot change faster.
    """
    return await engine.backtest(
        product or settings.default_product,
        interval,
        strategy,
        n_splits,
        fee_bps,
        slippage_bps,
    )


@router.get("/compare", response_model=ComparisonResponse)
async def compare(
    product: str | None = Query(default=None),
    interval: str = Query(default="1d", pattern="^(15m|1h|4h|1d)$"),
    strategies: str = Query(
        default="rf_direction,sma_crossover",
        description="Comma-separated strategy names",
    ),
    n_splits: int = Query(default=5, ge=2, le=10),
    fee_bps: float = Query(default=10.0, ge=0.0, le=200.0),
    slippage_bps: float = Query(default=5.0, ge=0.0, le=200.0),
    engine: SignalEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> ComparisonResponse:
    """Several strategies over identical folds and costs, plus a buy-and-hold row.

    Sorted by Sharpe descending. The buy-and-hold row is always present: a trend
    strategy in a bull market beats zero without beating the asset, and a comparison
    table that omits the asset invites exactly that misreading.
    """
    names = [s.strip() for s in strategies.split(",") if s.strip()]
    return await engine.compare(
        product or settings.default_product,
        interval,
        names,
        n_splits,
        fee_bps,
        slippage_bps,
    )


@router.get("/diagnostics", response_model=LeakageReportOut)
async def diagnostics(
    product: str | None = Query(default=None),
    interval: str = Query(default="1d", pattern="^(15m|1h|4h|1d)$"),
    strategy: str = Query(default="rf_direction"),
    engine: SignalEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> LeakageReportOut:
    """The leakage report for a strategy's assembled feature/label matrix.

    Flags a target that resolves no later than the features predicting it, and any
    single feature that reproduces the label under a shallow tree. Try
    `strategy=rf_leaky_demo` to see it fail on purpose.
    """
    result = await engine.backtest(
        product or settings.default_product,
        interval,
        strategy,
        settings.default_n_splits,
        settings.default_fee_bps,
        settings.default_slippage_bps,
    )
    return result.leakage
