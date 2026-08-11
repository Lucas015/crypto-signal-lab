"""Test fixtures.

Every test runs against synthetic bars with the live feed disabled, so the suite is
offline, deterministic, and cannot fail because an exchange was slow.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cslapi.config import Settings
from cslapi.datasource import SyntheticSource
from cslapi.main import create_app


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(
        use_synthetic_data=True,
        enable_live_feed=False,
        allowed_products=["BTC-USD", "ETH-USD"],
        default_product="BTC-USD",
        # Small enough to keep the suite fast; still exercises every code path.
        default_n_splits=3,
        result_ttl_seconds=600.0,
    )


@pytest.fixture(scope="session")
def source() -> SyntheticSource:
    # 900 bars clears the 200-bar warm-up with room for several folds.
    return SyntheticSource(n=900)


@pytest.fixture(scope="session")
def client(settings: Settings, source: SyntheticSource):
    """Session-scoped so the expensive fits are paid for once across the suite."""
    app = create_app(settings=settings, source=source)
    with TestClient(app) as c:
        yield c
