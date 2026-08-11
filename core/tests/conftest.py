import pandas as pd
import pytest

from csl.data import synthetic_ohlcv
from csl.features import build_features


@pytest.fixture(scope="session")
def bars() -> pd.DataFrame:
    """1,500 deterministic daily bars — enough to warm up the 200-bar EMA."""
    return synthetic_ohlcv(n=1500, seed=7)


@pytest.fixture(scope="session")
def short_bars() -> pd.DataFrame:
    """600 bars, for tests that do not need the long warm-up."""
    return synthetic_ohlcv(n=600, seed=11)


@pytest.fixture(scope="session")
def features(bars: pd.DataFrame) -> pd.DataFrame:
    return build_features(bars)
