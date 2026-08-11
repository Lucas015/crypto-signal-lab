"""Settings, from the environment with sensible local defaults.

Every value is overridable by a `CSL_`-prefixed environment variable, so the same
image runs locally and in a container without a code change.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from csl.data import GRANULARITY_SECONDS


class Settings(BaseSettings):
    """Service configuration."""

    model_config = SettingsConfigDict(env_prefix="CSL_", env_file=".env", extra="ignore")

    # --- data ------------------------------------------------------------
    default_product: str = "BTC-USD"
    default_interval: str = "1d"
    cache_dir: str = "../core/data/cache"
    #: Re-fetch candles from Coinbase when the cached file is older than this.
    #: Daily bars only change once a day, so refetching more often is pure waste.
    candle_max_age_hours: float = 6.0
    #: Products the service will serve. An allow-list, not a suggestion — without
    #: it, any caller could make the service fetch arbitrary symbols on demand.
    allowed_products: list[str] = Field(default=["BTC-USD", "ETH-USD", "SOL-USD"])

    # --- compute ---------------------------------------------------------
    #: Seconds a fitted model / backtest result stays valid. One hour on daily
    #: bars is generous; the underlying data cannot change faster than that.
    result_ttl_seconds: float = 3600.0
    #: Concurrent fits. Fitting is CPU-bound and runs in a thread, so this caps
    #: how much of the machine a burst of cold-cache requests can take.
    max_concurrent_fits: int = 2
    default_n_splits: int = 5
    default_fee_bps: float = 10.0
    default_slippage_bps: float = 5.0

    # --- live feed -------------------------------------------------------
    enable_live_feed: bool = True
    coinbase_ws_url: str = "wss://ws-feed.exchange.coinbase.com"
    #: Minimum seconds between pushes to a client. Coinbase can emit many trades
    #: per second; recomputing features and fanning out on every one would burn
    #: CPU to move a chart by less than a pixel.
    stream_throttle_seconds: float = 1.0
    #: Bars kept in memory for live feature recomputation. Must exceed the longest
    #: feature window (200) with room to spare, or the recomputed tail is NaN.
    live_history_bars: int = 400
    feed_reconnect_seconds: float = 5.0

    # --- http ------------------------------------------------------------
    cors_origins: list[str] = Field(default=["http://localhost:3000"])

    #: Use synthetic bars instead of fetching. Set by the test suite so the
    #: service is exercised without touching the network.
    use_synthetic_data: bool = False

    @field_validator("default_interval")
    @classmethod
    def _known_interval(cls, v: str) -> str:
        if v not in GRANULARITY_SECONDS:
            raise ValueError(
                f"unknown interval {v!r}; expected one of {sorted(GRANULARITY_SECONDS)}"
            )
        return v


def get_settings() -> Settings:
    """Build settings from the environment.

    Not cached: the tests construct apps with different settings in one process,
    and an `lru_cache` here would leak the first test's configuration into the rest.
    Settings are read once per app at startup, so this costs nothing in production.
    """
    return Settings()
