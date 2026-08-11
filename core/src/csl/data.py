"""Market data loading.

Deliberately not ``yfinance``. It scrapes an undocumented endpoint, rate-limits
aggressively, and returns adjusted series that change retroactively — fine for a
classroom notebook, unusable behind a public API.

Coinbase Exchange's public market-data endpoints are documented, need no API key,
and return immutable historical candles. :func:`fetch_coinbase_candles` is the
production path; :func:`synthetic_ohlcv` generates deterministic bars so the test
suite never touches the network.

``httpx`` is an optional dependency (``pip install crypto-signal-lab[data]``) and
is imported lazily, so the research core works without it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "GRANULARITY_SECONDS",
    "OHLCV_COLUMNS",
    "fetch_coinbase_candles",
    "load_cached",
    "normalize_ohlcv",
    "synthetic_ohlcv",
]

COINBASE_URL = "https://api.exchange.coinbase.com"
OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]

#: Bar sizes Coinbase serves, mapped from our interval strings.
GRANULARITY_SECONDS = {"15m": 900, "1h": 3600, "4h": 21600, "1d": 86400}

#: Coinbase caps each candles response at 300 rows.
_MAX_CANDLES_PER_REQUEST = 300


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce an arbitrary OHLCV frame into the shape the rest of the library expects.

    Lower-cases columns, sorts the index, drops duplicate timestamps (keeping the
    last), and validates that bars are internally consistent. Run this on anything
    that did not come from :func:`fetch_coinbase_candles`.

    Raises
    ------
    ValueError
        If required columns are missing, prices are non-positive, or any bar has
        ``high < low`` — all signs of a malformed feed rather than a market event.
    """
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    missing = set(OHLCV_COLUMNS) - set(out.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    out = out[OHLCV_COLUMNS].astype("float64")

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True)
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index.name = "timestamp"

    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC contains non-positive prices")
    if (out["high"] < out["low"]).any():
        bad = out.index[out["high"] < out["low"]][:3].tolist()
        raise ValueError(f"bars with high < low, e.g. {bad}")
    if (out["volume"] < 0).any():
        raise ValueError("negative volume")

    return out


def fetch_coinbase_candles(
    product_id: str = "BTC-USD",
    *,
    interval: str = "1d",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    pause: float = 0.34,
    timeout: float = 20.0,
) -> pd.DataFrame:
    """Fetch historical candles from Coinbase Exchange's public API.

    Parameters
    ----------
    product_id:
        Coinbase product, e.g. ``"BTC-USD"``, ``"ETH-USD"``.
    interval:
        One of :data:`GRANULARITY_SECONDS`.
    start, end:
        Inclusive bounds. ``end`` defaults to now; ``start`` defaults to five
        years before ``end``.
    pause:
        Seconds between requests. The public tier allows ~3 requests/second, and
        the default keeps a margin — pagination over five years of daily bars is
        only a handful of calls.

    Returns
    -------
    Normalised OHLCV frame, UTC-naive index, ascending.

    Notes
    -----
    The most recent candle is still forming and its close will change. It is
    dropped, because a strategy that trains on partially-formed bars is training
    on data it cannot have at decision time.
    """
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError(
            "fetch_coinbase_candles needs httpx: pip install 'crypto-signal-lab[data]'"
        ) from exc

    granularity = GRANULARITY_SECONDS.get(interval)
    if granularity is None:
        raise ValueError(
            f"unsupported interval {interval!r}; Coinbase serves {sorted(GRANULARITY_SECONDS)}"
        )

    end_ts = pd.Timestamp(end) if end is not None else pd.Timestamp.utcnow().floor("min")
    end_ts = end_ts.tz_localize(None) if end_ts.tz is not None else end_ts
    start_ts = pd.Timestamp(start) if start is not None else end_ts - pd.DateOffset(years=5)
    start_ts = start_ts.tz_localize(None) if start_ts.tz is not None else start_ts
    if start_ts >= end_ts:
        raise ValueError(f"start ({start_ts}) must be before end ({end_ts})")

    window = pd.Timedelta(seconds=granularity * _MAX_CANDLES_PER_REQUEST)
    frames: list[pd.DataFrame] = []

    with httpx.Client(timeout=timeout, headers={"User-Agent": "crypto-signal-lab"}) as client:
        cursor = start_ts
        while cursor < end_ts:
            chunk_end = min(cursor + window, end_ts)
            response = client.get(
                f"{COINBASE_URL}/products/{product_id}/candles",
                params={
                    "granularity": granularity,
                    "start": cursor.isoformat(),
                    "end": chunk_end.isoformat(),
                },
            )
            response.raise_for_status()
            rows = response.json()
            if rows:
                # Coinbase returns [time, low, high, open, close, volume], newest first.
                frame = pd.DataFrame(
                    rows, columns=["time", "low", "high", "open", "close", "volume"]
                )
                frame.index = pd.to_datetime(frame.pop("time"), unit="s", utc=True)
                frames.append(frame)
            cursor = chunk_end
            if cursor < end_ts:
                time.sleep(pause)

    if not frames:
        raise RuntimeError(
            f"Coinbase returned no candles for {product_id} between {start_ts} and {end_ts}"
        )

    combined = normalize_ohlcv(pd.concat(frames))
    # Drop the still-forming final bar.
    bar = pd.Timedelta(seconds=granularity)
    if len(combined) and combined.index[-1] + bar > end_ts:
        combined = combined.iloc[:-1]
    return combined.loc[start_ts:end_ts]


def load_cached(
    product_id: str = "BTC-USD",
    *,
    interval: str = "1d",
    cache_dir: str | Path = "data/cache",
    max_age_hours: float = 12.0,
    **fetch_kwargs,
) -> pd.DataFrame:
    """Fetch with a local Parquet cache.

    Re-fetches when the cached file is older than ``max_age_hours``. Keeps
    iteration fast and keeps vendor data out of git — ``data/cache/`` is
    gitignored, and it should stay that way: redistributing exchange data is a
    separate licensing question from publishing code.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{product_id.replace('-', '_')}_{interval}.parquet"

    if path.exists():
        age_hours = (time.time() - path.stat().st_mtime) / 3600.0
        if age_hours < max_age_hours:
            return normalize_ohlcv(pd.read_parquet(path))

    frame = fetch_coinbase_candles(product_id, interval=interval, **fetch_kwargs)
    frame.to_parquet(path)
    return frame


def synthetic_ohlcv(
    n: int = 1500,
    *,
    seed: int = 7,
    start: str = "2019-01-01",
    interval: str = "1d",
    s0: float = 8_000.0,
    annual_drift: float = 0.35,
    annual_vol: float = 0.65,
    regime_switching: bool = True,
) -> pd.DataFrame:
    """Deterministic synthetic bars with crypto-like statistics.

    Used by the test suite so tests are fast, offline and reproducible. Also
    useful as a null hypothesis: a strategy that shows a strong Sharpe on data
    with *no* exploitable structure is overfitting the harness, and running your
    candidate against this before running it against BTC is a cheap sanity check.

    Parameters
    ----------
    regime_switching:
        Alternate between calm and turbulent volatility. Without it, returns are
        homoskedastic in a way real crypto never is, and volatility-based features
        become degenerate.

    Notes
    -----
    Geometric Brownian motion with a two-state vol regime. There is deliberately
    no predictable signal: returns are independent by construction, so the *only*
    honest result on this data is a Sharpe statistically indistinguishable from
    the cost drag.
    """
    rng = np.random.default_rng(seed)
    freq = {"1d": "D", "4h": "4h", "1h": "h", "15m": "15min"}[interval]
    from csl.features import BARS_PER_YEAR

    bars_per_year = BARS_PER_YEAR[interval]
    index = pd.date_range(start=start, periods=n, freq=freq, name="timestamp")

    mu = annual_drift / bars_per_year
    sigma = annual_vol / np.sqrt(bars_per_year)

    if regime_switching:
        # Persistent regimes: roughly 60-bar blocks alternating calm/turbulent.
        blocks = rng.integers(40, 90, size=n // 40 + 2)
        scale = np.concatenate(
            [np.full(b, 0.6 if i % 2 == 0 else 1.7) for i, b in enumerate(blocks)]
        )[:n]
    else:
        scale = np.ones(n)

    shocks = rng.standard_normal(n) * sigma * scale
    log_close = np.log(s0) + np.cumsum(mu - 0.5 * (sigma * scale) ** 2 + shocks)
    close = np.exp(log_close)

    open_ = np.concatenate([[s0], close[:-1]])
    # Intrabar range scaled to that bar's realised move, so high/low are coherent.
    spread = np.abs(shocks) * close * rng.uniform(0.4, 1.4, size=n)
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    low = np.maximum(low, close * 0.5)  # keep prices positive
    volume = rng.lognormal(mean=9.0, sigma=0.6, size=n) * (1.0 + 3.0 * np.abs(shocks) / sigma)

    return normalize_ohlcv(
        pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )
    )
