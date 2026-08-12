"""Response models.

These are the API's contract with the front end. They are also what generates the
OpenAPI schema at `/docs`, so the Next.js client can be typed from them rather than
from hand-written guesses.

Field descriptions carry the caveats — particularly around staleness and what
"live" does and does not mean here — because a number served without its caveat is
how a research result turns into a trading mistake.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str = "ok"
    api_version: str
    core_version: str
    uptime_seconds: float
    live_feed_enabled: bool
    live_feed_connected: bool = Field(
        description="Whether the Coinbase WebSocket is currently attached. False "
        "means REST endpoints still work but the stream is silent."
    )


class StrategyInfo(BaseModel):
    name: str
    interval: str
    is_fittable: bool
    params: dict = Field(description="Hyperparameters this strategy was constructed with")
    summary: str | None = Field(
        default=None, description="First line of the strategy's docstring"
    )
    leaks_by_design: bool = Field(
        default=False,
        description="True for the deliberately broken demonstration baseline. Present "
        "so a UI can label it rather than presenting it as a candidate.",
    )


class DataSourceInfo(BaseModel):
    """Provenance for whatever the service is currently serving."""

    name: str
    is_synthetic: bool = Field(
        description="True when these are generated bars rather than market data. A UI "
        "must say so, because every number downstream is then about nothing."
    )
    attribution: str
    docs_url: str | None = None
    product: str
    interval: str
    bars: int
    first_bar: datetime
    last_bar: datetime


class Candle(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class CandleSeries(BaseModel):
    product: str
    interval: str
    count: int
    candles: list[Candle]


class SignalResponse(BaseModel):
    product: str
    interval: str
    strategy: str
    as_of: datetime = Field(
        description="Opening timestamp of the bar the signal was computed from, which "
        "is how exchanges label candles. NOT the time of the request, and not the "
        "moment the bar closed: see bar_close."
    )
    bar_close: datetime = Field(
        description="When that bar actually closed, so as_of plus one interval. This is "
        "the instant the signal became knowable."
    )
    bar_age_hours: float = Field(
        description="Hours since the bar closed, not since it opened. On daily data this "
        "runs 0 to 24; measuring from as_of instead would overstate staleness by a full "
        "bar and make a fresh signal look a day old."
    )
    next_bar_at: datetime = Field(
        description="When the next bar closes, which is the earliest this signal can "
        "change. Nothing the model does between now and then will move it."
    )
    position: float = Field(description="Target position: 1 = fully long, 0 = flat")
    probability: float | None = Field(
        default=None, description="Model's probability of 'up', where it exposes one"
    )
    direction: str = Field(description="'long' or 'flat'")
    sma_gap: float | None = Field(
        default=None,
        description="Signed normalised distance to the 10/60 crossover. Moves with "
        "every tick, unlike the signal itself, which only changes on a new bar.",
    )
    features: dict[str, float] = Field(description="The feature row the signal was computed from")
    trained_on_bars: int
    fitted_at: datetime
    disclaimer: str = (
        "Research output, not financial advice, and not a recommendation to trade."
    )


class FoldRow(BaseModel):
    fold: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    n_train: int
    n_test: int
    purged: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    log_loss: float | None = Field(
        default=None,
        description="Only present for strategies exposing a probability. A proper "
        "scoring rule, unlike accuracy: ln(2) = 0.693 is what an uninformative "
        "forecast scores, so a value at that level means the probabilities carry "
        "nothing even if accuracy looks acceptable.",
    )


class EquityPoint(BaseModel):
    timestamp: datetime
    equity: float
    benchmark_equity: float
    drawdown: float
    position: float


class LeakageFinding(BaseModel):
    check: str
    severity: str
    message: str


class LeakageReportOut(BaseModel):
    passed: bool
    findings: list[LeakageFinding]


class BacktestResponse(BaseModel):
    product: str
    interval: str
    strategy: str
    params: dict
    label: str
    n_splits: int
    fee_bps: float
    slippage_bps: float
    execution_lag: int = Field(
        description="Bars between observing a signal and holding the position. Always "
        ">= 1: a signal from a bar's close cannot be filled at that close."
    )
    oos_start: datetime
    oos_end: datetime
    # Values are nullable: Sharpe is undefined for a constant return series and
    # ROC-AUC for a single-class fold. null says "undefined"; 0 would be a lie.
    stats: dict[str, float | None] = Field(description="Strategy performance, net of costs")
    benchmark_stats: dict[str, float | None] = Field(
        description="Buy-and-hold over the same window"
    )
    oos_accuracy: float
    folds: list[FoldRow]
    equity: list[EquityPoint]
    leakage: LeakageReportOut
    computed_at: datetime
    cached: bool = Field(description="True when served from cache rather than freshly fitted")
    disclaimer: str = (
        "Backtested on historical data with modelled costs. Past simulated "
        "performance is not indicative of future results."
    )


class ComparisonRow(BaseModel):
    strategy: str
    sharpe: float
    cagr: float
    max_drawdown: float
    calmar: float
    n_trades: float
    exposure: float
    oos_accuracy: float | None
    excess_sharpe_vs_hold: float
    leakage_flagged: bool


class ComparisonResponse(BaseModel):
    product: str
    interval: str
    n_splits: int
    fee_bps: float
    slippage_bps: float
    rows: list[ComparisonRow]
    computed_at: datetime


# --- websocket payloads ---------------------------------------------------


class TickUpdate(BaseModel):
    """Pushed on the live stream.

    Market-wide only: `price` and `indicators` are true for every subscriber to a
    product. The signal is **not** here — it is per-strategy and per-bar, and a tick
    fans out to every subscriber of a product regardless of the strategy they asked
    for, so a signal on this stream would reach clients it does not belong to. It is
    sent once per connection in the snapshot instead.
    """

    type: str = "tick"
    product: str
    price: float
    timestamp: datetime
    change_24h_pct: float | None = None
    indicators: dict[str, float] = Field(
        default_factory=dict,
        description="Features recomputed against the in-progress bar. These move "
        "continuously, unlike the signal.",
    )


class StreamError(BaseModel):
    type: str = "error"
    message: str
