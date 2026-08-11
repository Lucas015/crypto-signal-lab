"""Performance statistics for a series of periodic returns.

All functions take *simple* (not log) returns and treat NaN as "no data" rather
than as a zero return, so a partially warmed-up series is not silently padded
with flat bars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "annualized_return",
    "annualized_volatility",
    "calmar_ratio",
    "drawdown_series",
    "equity_curve",
    "hit_rate",
    "max_drawdown",
    "performance_stats",
    "sharpe_ratio",
    "sortino_ratio",
]


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Compounded equity from simple returns.

    Uses ``cumprod``, not ``cumsum``. Summing returns is a common shortcut that
    overstates long-run performance for winning strategies and understates
    drawdown depth — on a multi-year crypto series the gap is large enough to
    change the conclusion.
    """
    return initial * (1.0 + returns.fillna(0.0)).cumprod()


def annualized_return(returns: pd.Series, bars_per_year: int) -> float:
    """Geometric annualised return (CAGR) implied by the return series."""
    r = returns.dropna()
    if r.empty:
        return float("nan")
    total_growth = float((1.0 + r).prod())
    if total_growth <= 0:
        return -1.0  # the account was wiped out; CAGR is undefined below this
    years = len(r) / bars_per_year
    return total_growth ** (1.0 / years) - 1.0 if years > 0 else float("nan")


def annualized_volatility(returns: pd.Series, bars_per_year: int) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(bars_per_year))


def sharpe_ratio(returns: pd.Series, bars_per_year: int, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio.

    ``risk_free`` is an annual rate, converted to per-bar before subtracting.
    """
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - risk_free / bars_per_year
    sd = excess.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(bars_per_year))


def sortino_ratio(returns: pd.Series, bars_per_year: int, risk_free: float = 0.0) -> float:
    """Like Sharpe, but penalising downside deviation only."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - risk_free / bars_per_year
    downside = excess.clip(upper=0.0)
    dd = np.sqrt((downside**2).mean())
    if dd == 0:
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(bars_per_year))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak, as a non-positive series."""
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline, as a negative fraction."""
    dd = drawdown_series(returns)
    return float(dd.min()) if not dd.empty else float("nan")


def calmar_ratio(returns: pd.Series, bars_per_year: int) -> float:
    """CAGR divided by the depth of the worst drawdown."""
    mdd = max_drawdown(returns)
    if not np.isfinite(mdd) or mdd == 0:
        return float("nan")
    return annualized_return(returns, bars_per_year) / abs(mdd)


def hit_rate(returns: pd.Series) -> float:
    """Share of non-flat bars that were positive.

    Flat bars are excluded from the denominator: for a long/flat strategy most
    bars are flat by construction, and counting them as neither wins nor losses
    keeps the number interpretable.
    """
    r = returns.dropna()
    active = r[r != 0.0]
    if active.empty:
        return float("nan")
    return float((active > 0).mean())


def performance_stats(
    returns: pd.Series,
    *,
    bars_per_year: int,
    risk_free: float = 0.0,
    positions: pd.Series | None = None,
) -> dict[str, float]:
    """Summarise a return series as a flat dict of scalars.

    Parameters
    ----------
    positions:
        Optional position series aligned to ``returns``. When supplied, adds
        ``exposure``, ``turnover`` and ``n_trades`` — the numbers that reveal
        whether an attractive Sharpe is actually reachable after paying to trade
        that often.
    """
    r = returns.dropna()
    stats: dict[str, float] = {
        "n_bars": float(len(r)),
        "total_return": float((1.0 + r).prod() - 1.0) if not r.empty else float("nan"),
        "cagr": annualized_return(r, bars_per_year),
        "ann_volatility": annualized_volatility(r, bars_per_year),
        "sharpe": sharpe_ratio(r, bars_per_year, risk_free),
        "sortino": sortino_ratio(r, bars_per_year, risk_free),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar_ratio(r, bars_per_year),
        "hit_rate": hit_rate(r),
        "best_bar": float(r.max()) if not r.empty else float("nan"),
        "worst_bar": float(r.min()) if not r.empty else float("nan"),
    }

    if positions is not None:
        pos = positions.reindex(r.index).fillna(0.0)
        changes = pos.diff().abs().fillna(pos.abs())
        stats["exposure"] = float((pos != 0).mean())
        stats["turnover"] = float(changes.sum())
        stats["n_trades"] = float((changes > 0).sum())
    return stats
