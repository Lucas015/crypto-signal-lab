"""Strictly causal, scale-free features.

Two rules govern every function here, and both are enforced by tests:

1. **Causality.** The value at bar ``t`` depends only on bars ``<= t``. No
   centred windows, no ``bfill``, no full-sample statistics (a global
   ``StandardScaler`` is a leak, so scaling is always rolling).
2. **Scale invariance.** Features are dimensionless — log ratios, percentages,
   z-scores. A tree trained on 2020 price *levels* has no way to generalise to
   2025 levels; the feature matrix must look statistically similar across the
   whole sample.

``build_features`` is the entry point. Individual indicators are exported so
strategies can compose their own matrices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "atr",
    "bollinger_position",
    "build_features",
    "ema",
    "log_ratio",
    "macd_histogram",
    "rate_of_change",
    "realized_volatility",
    "rolling_zscore",
    "rsi",
    "sma",
    "stochastic",
    "FEATURE_SPEC",
]

# Bars per year, used to annualise volatility. Crypto trades continuously.
BARS_PER_YEAR = {"1d": 365, "4h": 365 * 6, "1h": 365 * 24, "15m": 365 * 96}


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------


def sma(s: pd.Series, window: int) -> pd.Series:
    """Simple moving average. ``min_periods=window`` so the warm-up is NaN
    rather than a partial average computed from fewer bars."""
    return s.rolling(window, min_periods=window).mean()


def ema(s: pd.Series, span: int) -> pd.Series:
    """Exponentially weighted moving average."""
    return s.ewm(span=span, min_periods=span, adjust=False).mean()


def log_ratio(numer: pd.Series, denom: pd.Series) -> pd.Series:
    """``log(a / b)`` — a symmetric, dimensionless distance between two levels.

    Preferred over ``a - b`` (which carries price units) and over ``a / b``
    (which is asymmetric around 1.0).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(numer / denom)
    return pd.Series(out, index=numer.index).replace([np.inf, -np.inf], np.nan)


def rolling_zscore(s: pd.Series, window: int) -> pd.Series:
    """Standardise against a trailing window, never the full sample."""
    mu = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std(ddof=0)
    return (s - mu) / sd.replace(0.0, np.nan)


# --------------------------------------------------------------------------
# indicators
# --------------------------------------------------------------------------


def rate_of_change(close: pd.Series, window: int) -> pd.Series:
    """Percentage change over ``window`` bars."""
    return close.pct_change(window) * 100.0


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing.

    Wilder's original formulation is an EWMA with ``alpha = 1/window``, which is
    what ``ewm(alpha=...)`` gives. A plain rolling mean of gains and losses is a
    common shortcut that produces a visibly different series.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 means an unbroken run of gains -> RSI saturates at 100.
    return out.where(avg_loss.notna() & (avg_loss != 0.0), 100.0).where(avg_gain.notna())


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
    smooth: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic oscillator ``(%K, %D)``, both already bounded to [0, 100]."""
    lowest = low.rolling(window, min_periods=window).min()
    highest = high.rolling(window, min_periods=window).max()
    span = (highest - lowest).replace(0.0, np.nan)
    k = 100.0 * (close - lowest) / span
    d = k.rolling(smooth, min_periods=smooth).mean()
    return k, d


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range (Wilder-smoothed). Carries price units — divide by
    close before using it as a feature."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()


def realized_volatility(close: pd.Series, window: int, bars_per_year: int) -> pd.Series:
    """Annualised standard deviation of log returns over a trailing window."""
    log_ret = np.log(close).diff()
    return log_ret.rolling(window, min_periods=window).std(ddof=0) * np.sqrt(bars_per_year)


def bollinger_position(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.Series:
    """Where price sits inside its Bollinger band: 0 = lower, 1 = upper.

    Values outside [0, 1] are breakouts and are deliberately not clipped.
    """
    mid = sma(close, window)
    sd = close.rolling(window, min_periods=window).std(ddof=0)
    width = (2.0 * n_std * sd).replace(0.0, np.nan)
    return (close - (mid - n_std * sd)) / width


def macd_histogram(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.Series:
    """MACD histogram normalised by price, so it is comparable across regimes."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, min_periods=signal, adjust=False).mean()
    return (macd_line - signal_line) / close


# --------------------------------------------------------------------------
# feature matrix
# --------------------------------------------------------------------------

#: Human-readable description of every column ``build_features`` emits. Kept
#: beside the builder so the API can serve it and docs cannot drift.
FEATURE_SPEC: dict[str, str] = {
    "ret_1": "log return over 1 bar",
    "ret_5": "log return over 5 bars",
    "ret_10": "log return over 10 bars",
    "ret_20": "log return over 20 bars",
    "ema_ratio_10_30": "log(EMA10 / EMA30) — short-vs-medium trend",
    "ema_ratio_30_200": "log(EMA30 / EMA200) — medium-vs-long trend",
    "close_over_ema10": "log(close / EMA10) — stretch from short trend",
    "close_over_ema30": "log(close / EMA30) — stretch from medium trend",
    "sma_gap_10_60": "(SMA10 - SMA60) / SMA60 — signed distance to the classic crossover",
    "rsi_14": "RSI(14), rescaled to [0, 1]",
    "roc_10": "rate of change over 10 bars, %",
    "roc_30": "rate of change over 30 bars, %",
    "stoch_k_14": "stochastic %K(14), rescaled to [0, 1]",
    "stoch_d_14": "stochastic %D(14, 3), rescaled to [0, 1]",
    "atr_pct_14": "ATR(14) / close — normalised range",
    "vol_10": "annualised realised volatility, 10-bar window",
    "vol_30": "annualised realised volatility, 30-bar window",
    "vol_ratio_10_30": "log(vol_10 / vol_30) — volatility expansion vs contraction",
    "bb_pos_20": "position within Bollinger(20, 2): 0 = lower band, 1 = upper",
    "macd_hist": "MACD(12, 26, 9) histogram / close",
    "volume_z_20": "z-score of log volume against a 20-bar trailing window",
    "ret_skew_30": "skewness of log returns, 30-bar window",
}


def build_features(
    ohlcv: pd.DataFrame,
    *,
    interval: str = "1d",
    dropna: bool = True,
) -> pd.DataFrame:
    """Build the standard dimensionless feature matrix from OHLCV bars.

    Parameters
    ----------
    ohlcv:
        Frame indexed by a monotonically increasing ``DatetimeIndex`` with
        columns ``open, high, low, close, volume`` (lower case).
    interval:
        Bar size, used only to annualise volatility. See :data:`BARS_PER_YEAR`.
    dropna:
        Drop the leading warm-up rows. Set ``False`` when you need the frame to
        stay aligned with the input index — for live inference, where you want
        the final row even if earlier rows are incomplete.

    Returns
    -------
    DataFrame with the columns described by :data:`FEATURE_SPEC`, in that order.

    Notes
    -----
    ``sma_gap_10_60`` deserves comment. The signed, normalised distance between
    a 10- and 60-bar SMA is exactly the quantity whose *sign* defines the
    textbook crossover signal. Including it as a feature is fine and useful.
    Using that sign as the *label* is not, because the label would then be a
    deterministic function of a feature measured at the same instant — a model
    scores ~95% by rediscovering an inequality it was handed. See
    :mod:`csl.labels` for labels that are genuinely forward-looking.
    """
    _validate_ohlcv(ohlcv)

    bars_per_year = BARS_PER_YEAR.get(interval)
    if bars_per_year is None:
        raise ValueError(
            f"unknown interval {interval!r}; expected one of {sorted(BARS_PER_YEAR)}"
        )

    close = ohlcv["close"].astype("float64")
    high = ohlcv["high"].astype("float64")
    low = ohlcv["low"].astype("float64")
    volume = ohlcv["volume"].astype("float64")

    log_close = np.log(close)
    k, d = stochastic(high, low, close, window=14, smooth=3)
    vol_10 = realized_volatility(close, 10, bars_per_year)
    vol_30 = realized_volatility(close, 30, bars_per_year)
    log_ret = log_close.diff()

    out = pd.DataFrame(index=ohlcv.index)
    out["ret_1"] = log_ret
    out["ret_5"] = log_close.diff(5)
    out["ret_10"] = log_close.diff(10)
    out["ret_20"] = log_close.diff(20)
    out["ema_ratio_10_30"] = log_ratio(ema(close, 10), ema(close, 30))
    out["ema_ratio_30_200"] = log_ratio(ema(close, 30), ema(close, 200))
    out["close_over_ema10"] = log_ratio(close, ema(close, 10))
    out["close_over_ema30"] = log_ratio(close, ema(close, 30))
    sma_60 = sma(close, 60)
    out["sma_gap_10_60"] = (sma(close, 10) - sma_60) / sma_60
    out["rsi_14"] = rsi(close, 14) / 100.0
    out["roc_10"] = rate_of_change(close, 10)
    out["roc_30"] = rate_of_change(close, 30)
    out["stoch_k_14"] = k / 100.0
    out["stoch_d_14"] = d / 100.0
    out["atr_pct_14"] = atr(high, low, close, 14) / close
    out["vol_10"] = vol_10
    out["vol_30"] = vol_30
    out["vol_ratio_10_30"] = log_ratio(vol_10, vol_30)
    out["bb_pos_20"] = bollinger_position(close, 20, 2.0)
    out["macd_hist"] = macd_histogram(close)
    # Volume can legitimately be zero on illiquid bars; log1p keeps those finite.
    out["volume_z_20"] = rolling_zscore(np.log1p(volume), 20)
    out["ret_skew_30"] = log_ret.rolling(30, min_periods=30).skew()

    out = out[list(FEATURE_SPEC)]
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna() if dropna else out


def _validate_ohlcv(ohlcv: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(ohlcv.columns)
    if missing:
        raise ValueError(f"ohlcv missing required columns: {sorted(missing)}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TypeError(f"ohlcv must have a DatetimeIndex, got {type(ohlcv.index).__name__}")
    if not ohlcv.index.is_monotonic_increasing:
        raise ValueError("ohlcv index must be sorted ascending")
    if ohlcv.index.has_duplicates:
        dupes = ohlcv.index[ohlcv.index.duplicated()].unique()[:3].tolist()
        raise ValueError(f"ohlcv index has duplicate timestamps, e.g. {dupes}")
