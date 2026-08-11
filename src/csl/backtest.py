"""Cost-aware vectorised backtester.

Three modelling choices matter more than anything else in this file, and they
are the three the textbook version of this exercise gets wrong.

**Execution lag.** A signal derived from the bar-``t`` close cannot be filled at
the bar-``t`` close — that price is already history by the time the close is
known. Positions are therefore shifted forward by ``execution_lag`` bars
(default 1), so the signal from bar ``t`` earns the return of bar ``t+1``.
Omitting this shift is the second-most-common way to manufacture a beautiful
equity curve.

**Costs.** Every change in position pays fees and slippage on the traded
notional. A daily crossover strategy trades often enough that 10 bps per side
is the difference between a profitable chart and a losing book, so costs are a
required parameter with retail-realistic defaults rather than an afterthought.

**Compounding.** Equity is ``cumprod``, not ``cumsum``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from csl.features import BARS_PER_YEAR
from csl.metrics import drawdown_series, equity_curve, performance_stats

__all__ = ["BacktestResult", "CostModel", "run_backtest", "compare"]


@dataclass(frozen=True)
class CostModel:
    """Round-trip trading frictions, in basis points of traded notional.

    Parameters
    ----------
    fee_bps:
        Exchange fee per side. Defaults to 10 bps — a retail taker tier on a
        major venue. Maker rebates and volume tiers can take this well below 5.
    slippage_bps:
        Expected adverse price move per side, covering spread and market impact.
        For BTC daily bars at retail size 5 bps is generous; for illiquid alts
        or intraday bars it is optimistic.
    """

    fee_bps: float = 10.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("costs must be non-negative")

    @property
    def per_side(self) -> float:
        """Total one-way cost as a fraction of notional."""
        return (self.fee_bps + self.slippage_bps) / 10_000.0

    @classmethod
    def free(cls) -> CostModel:
        """A zero-cost model. Useful for isolating how much of a result is
        signal and how much was being eaten by frictions — never for a headline
        number."""
        return cls(fee_bps=0.0, slippage_bps=0.0)


@dataclass
class BacktestResult:
    """Everything the backtester produces, kept together so the API layer and
    notebooks read the same object."""

    returns: pd.Series
    positions: pd.Series
    costs: pd.Series
    equity: pd.Series
    drawdown: pd.Series
    benchmark_returns: pd.Series
    benchmark_equity: pd.Series
    stats: dict[str, float]
    benchmark_stats: dict[str, float]
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def gross_returns(self) -> pd.Series:
        """Returns before costs — ``returns + costs``."""
        return self.returns + self.costs

    def summary(self) -> pd.DataFrame:
        """Side-by-side stats table for the strategy and buy-and-hold."""
        return pd.DataFrame(
            {"strategy": self.stats, "buy_and_hold": self.benchmark_stats}
        )

    def to_dict(self) -> dict[str, object]:
        """JSON-ready payload for serving over HTTP."""
        return {
            "stats": self.stats,
            "benchmark_stats": self.benchmark_stats,
            "meta": self.meta,
            "series": {
                "timestamp": [t.isoformat() for t in self.equity.index],
                "equity": self.equity.round(6).tolist(),
                "benchmark_equity": self.benchmark_equity.round(6).tolist(),
                "drawdown": self.drawdown.round(6).tolist(),
                "position": self.positions.round(4).tolist(),
            },
        }


def run_backtest(
    close: pd.Series,
    signal: pd.Series,
    *,
    costs: CostModel | None = None,
    execution_lag: int = 1,
    interval: str = "1d",
    allow_short: bool = False,
    max_leverage: float = 1.0,
    risk_free: float = 0.0,
) -> BacktestResult:
    """Backtest a target-position signal against realised prices.

    Parameters
    ----------
    close:
        Close prices, indexed by a sorted ``DatetimeIndex``.
    signal:
        Target position for each bar, as a fraction of equity. ``1`` = fully
        long, ``0`` = flat, ``-1`` = fully short. Binary classifier output works
        directly; probabilities can be passed through for a sized position.
        Only the index intersection with ``close`` is used.
    costs:
        Fee and slippage model. Defaults to :class:`CostModel` (10 + 5 bps per
        side). Pass ``CostModel.free()`` deliberately if you want gross numbers.
    execution_lag:
        Bars between observing the signal and holding the position. Must be
        ``>= 1``; zero would fill at a price that was not yet observable.
    interval:
        Bar size, for annualising. See :data:`csl.features.BARS_PER_YEAR`.
    allow_short:
        When ``False`` (default), negative signals are clipped to flat. Shorting
        BTC has funding costs this model does not simulate, so the honest
        default is long/flat.
    max_leverage:
        Absolute cap on position size after clipping.

    Returns
    -------
    BacktestResult

    Notes
    -----
    The benchmark is buy-and-hold over the identical window, charged one entry
    cost. Comparing a strategy to zero rather than to holding the asset is how
    trend strategies get credit for a bull market they merely sat through.
    """
    if execution_lag < 1:
        raise ValueError(
            f"execution_lag must be >= 1, got {execution_lag}. A lag of 0 fills at "
            "a price that was not observable when the signal was generated."
        )
    if max_leverage <= 0:
        raise ValueError(f"max_leverage must be positive, got {max_leverage}")

    bars_per_year = BARS_PER_YEAR.get(interval)
    if bars_per_year is None:
        raise ValueError(f"unknown interval {interval!r}; expected one of {sorted(BARS_PER_YEAR)}")

    costs = costs if costs is not None else CostModel()

    close, signal = _align(close, signal)

    # Asset return realised over bar t (close-to-close).
    asset_return = close.pct_change()

    target = signal.astype("float64")
    lower = -max_leverage if allow_short else 0.0
    target = target.clip(lower=lower, upper=max_leverage)

    # The position held during bar t was decided execution_lag bars earlier.
    position = target.shift(execution_lag).fillna(0.0)

    # Traded notional this bar. The first entry pays from flat, hence fillna.
    traded = position.diff().abs().fillna(position.abs())
    cost_series = traded * costs.per_side

    strategy_returns = (position * asset_return).fillna(0.0) - cost_series

    benchmark_returns = asset_return.fillna(0.0).copy()
    if len(benchmark_returns) > 0:
        # Buy-and-hold pays to get in once.
        first = benchmark_returns.index[0]
        benchmark_returns.loc[first] = benchmark_returns.loc[first] - costs.per_side

    return BacktestResult(
        returns=strategy_returns,
        positions=position,
        costs=cost_series,
        equity=equity_curve(strategy_returns),
        drawdown=drawdown_series(strategy_returns),
        benchmark_returns=benchmark_returns,
        benchmark_equity=equity_curve(benchmark_returns),
        stats=performance_stats(
            strategy_returns,
            bars_per_year=bars_per_year,
            risk_free=risk_free,
            positions=position,
        ),
        benchmark_stats=performance_stats(benchmark_returns, bars_per_year=bars_per_year,
                                         risk_free=risk_free),
        meta={
            "interval": interval,
            "bars_per_year": bars_per_year,
            "execution_lag": execution_lag,
            "fee_bps": costs.fee_bps,
            "slippage_bps": costs.slippage_bps,
            "allow_short": allow_short,
            "max_leverage": max_leverage,
            "start": close.index[0].isoformat() if len(close) else None,
            "end": close.index[-1].isoformat() if len(close) else None,
            "total_cost_paid": float(cost_series.sum()),
        },
    )


def compare(results: dict[str, BacktestResult], sort_by: str = "sharpe") -> pd.DataFrame:
    """Stack several backtests into one comparison table.

    The buy-and-hold row is taken from the first result and added once, so a
    candidate model is always read against holding the asset rather than against
    zero.
    """
    if not results:
        raise ValueError("results is empty")

    rows = {name: res.stats for name, res in results.items()}
    first = next(iter(results.values()))
    rows["buy_and_hold"] = first.benchmark_stats

    table = pd.DataFrame(rows).T
    if sort_by not in table.columns:
        raise ValueError(f"unknown stat {sort_by!r}; available: {list(table.columns)}")
    return table.sort_values(sort_by, ascending=False)


def _align(close: pd.Series, signal: pd.Series) -> tuple[pd.Series, pd.Series]:
    if not isinstance(close.index, pd.DatetimeIndex):
        raise TypeError("close must have a DatetimeIndex")
    if not close.index.is_monotonic_increasing:
        raise ValueError("close index must be sorted ascending")

    idx = close.index.intersection(signal.index)
    if idx.empty:
        raise ValueError(
            "close and signal share no timestamps — they were probably built "
            "from different frames or different resampling"
        )
    close = close.loc[idx].astype("float64")
    signal = signal.loc[idx]

    if (close <= 0).any():
        raise ValueError("close contains non-positive prices")
    if signal.isna().any():
        # A missing signal is an unknown position, not a flat one; be explicit.
        raise ValueError(
            f"signal has {int(signal.isna().sum())} NaN values. Decide what a "
            "missing signal means (usually flat) and fill it before backtesting."
        )
    return close, signal.astype("float64")
