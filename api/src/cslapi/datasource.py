"""Where candles come from.

A two-line abstraction that buys a lot: the test suite runs the entire service
against deterministic synthetic bars, so no test touches the network, and CI cannot
fail because an exchange rate-limited it.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from csl.data import load_cached, synthetic_ohlcv
from cslapi.config import Settings


class DataSource(Protocol):
    """Anything that can produce normalised OHLCV bars."""

    def get_candles(self, product: str, interval: str) -> pd.DataFrame:
        """Return OHLCV bars, ascending, indexed by a UTC-naive DatetimeIndex."""
        ...


class CoinbaseSource:
    """Live candles from Coinbase's public API, via the library's Parquet cache."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def get_candles(self, product: str, interval: str) -> pd.DataFrame:
        return load_cached(
            product,
            interval=interval,
            cache_dir=self.settings.cache_dir,
            max_age_hours=self.settings.candle_max_age_hours,
        )


class SyntheticSource:
    """Deterministic synthetic bars. Used by the tests, and useful for demos.

    The seed is derived from the product name so different symbols return different
    series while any single symbol stays reproducible across restarts.
    """

    def __init__(self, n: int = 900) -> None:
        self.n = n

    def get_candles(self, product: str, interval: str) -> pd.DataFrame:
        return synthetic_ohlcv(
            n=self.n,
            seed=abs(hash(product)) % 10_000,
            interval=interval,
        )


def build_source(settings: Settings) -> DataSource:
    return SyntheticSource() if settings.use_synthetic_data else CoinbaseSource(settings)
