"""The tests that make the rest of the library trustworthy.

If these pass, no feature in the library can see the future and no label can be
mistaken for a forecast when it isn't one. Everything else is arithmetic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csl.diagnostics import (
    CausalityViolation,
    future_perturbation_test,
    truncation_test,
)
from csl.features import build_features
from csl.labels import (
    forward_direction,
    forward_return,
    legacy_crossover_signal,
    triple_barrier,
)
from csl.strategies import available_strategies

# ---------------------------------------------------------------------------
# the feature matrix cannot see the future
# ---------------------------------------------------------------------------


def test_build_features_is_causal_under_perturbation(bars):
    future_perturbation_test(build_features, bars, probes=6)


def test_build_features_is_causal_under_truncation(bars):
    truncation_test(build_features, bars, probes=6)


@pytest.mark.parametrize("strategy_name", sorted(available_strategies()))
def test_every_registered_strategy_builds_causal_features(strategy_name, bars):
    """Contract test applied to every plugin, including future contributions.

    A strategy that leaks through its own feature builder fails here even if it
    never touches :func:`csl.features.build_features`.
    """
    strategy = available_strategies()[strategy_name]()
    future_perturbation_test(strategy.build_features, bars, probes=3)
    truncation_test(strategy.build_features, bars, probes=3)


# ---------------------------------------------------------------------------
# the detector actually detects
# ---------------------------------------------------------------------------


def test_perturbation_test_catches_a_forward_shift(bars):
    """A negative shift is the canonical leak. It must not slip through."""

    def leaky(ohlcv: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"tomorrows_close": ohlcv["close"].shift(-1)}, index=ohlcv.index
        ).dropna()

    with pytest.raises(CausalityViolation, match="read the future"):
        future_perturbation_test(leaky, bars, probes=3, min_history=100)


def test_perturbation_test_catches_a_centred_window(bars):
    """Centred rolling windows average across the present, which is subtler."""

    def leaky(ohlcv: pd.DataFrame) -> pd.DataFrame:
        centred = ohlcv["close"].rolling(21, center=True, min_periods=21).mean()
        return pd.DataFrame({"centred_ma": centred / ohlcv["close"]}).dropna()

    with pytest.raises(CausalityViolation):
        future_perturbation_test(leaky, bars, probes=3, min_history=100)


def test_truncation_test_catches_full_sample_scaling(bars):
    """The classic: a StandardScaler fitted on the whole series.

    Perturbation alone can miss variants of this; truncation cannot, because the
    scaler's mean changes with how much data exists.
    """

    def leaky(ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = ohlcv["close"]
        scaled = (close - close.mean()) / close.std()
        return pd.DataFrame({"z_close": scaled}, index=ohlcv.index)

    with pytest.raises(CausalityViolation, match="did not exist yet"):
        truncation_test(leaky, bars, probes=3, min_history=100)


def test_truncation_test_catches_expanding_quantile(bars):
    def leaky(ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = ohlcv["close"]
        return pd.DataFrame({"pct_rank": close.rank(pct=True)}, index=ohlcv.index)

    with pytest.raises(CausalityViolation):
        truncation_test(leaky, bars, probes=3, min_history=100)


# ---------------------------------------------------------------------------
# labels resolve strictly in the future — except the one that admits it doesn't
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_forward_return_resolves_after_its_bar(bars, horizon):
    ls = forward_return(bars["close"], horizon=horizon)
    assert (ls.t_end > pd.Series(ls.frame.index, index=ls.frame.index)).all()
    # The final `horizon` bars have no answer yet and must be absent, not filled.
    assert len(ls) == len(bars) - horizon
    assert ls.frame.index[-1] == bars.index[-1 - horizon]


def test_forward_return_matches_a_hand_computation(bars):
    ls = forward_return(bars["close"], horizon=3)
    t = ls.frame.index[100]
    close = bars["close"]
    expected = np.log(close.iloc[103] / close.iloc[100])
    assert ls.label.loc[t] == pytest.approx(expected)
    assert ls.t_end.loc[t] == bars.index[103]


def test_forward_direction_deadband_drops_only_small_moves(bars):
    wide = forward_direction(bars["close"], horizon=1, deadband_bps=0.0)
    narrow = forward_direction(bars["close"], horizon=1, deadband_bps=100.0)
    assert len(narrow) < len(wide)
    # Every surviving bar moved at least 100 bps.
    surviving = forward_return(bars["close"], horizon=1).label.loc[narrow.frame.index]
    assert (surviving.abs() >= 0.01 - 1e-12).all()


def test_triple_barrier_t_end_is_the_touch_not_the_horizon(bars):
    ls = triple_barrier(bars["close"], horizon=10)
    idx = pd.Series(ls.frame.index, index=ls.frame.index)
    # Always strictly forward-looking...
    assert (ls.t_end > idx).all()
    # ...and at least some labels resolve early, which is the point of tracking
    # the touch time rather than assuming the worst case.
    bars_held = ls.frame.index.map(lambda t: bars.index.get_loc(t))
    end_pos = ls.t_end.map(lambda t: bars.index.get_loc(t))
    held = np.asarray(end_pos) - np.asarray(bars_held)
    assert held.min() >= 1
    assert held.max() <= 10
    assert (held < 10).any()


def test_triple_barrier_labels_agree_with_realised_returns(bars):
    ls = triple_barrier(bars["close"], horizon=10)
    upper = ls.frame[ls.frame["touched"] == "upper"]
    lower = ls.frame[ls.frame["touched"] == "lower"]
    assert (upper["label"] == 1).all()
    assert (upper["ret"] > 0).all()
    assert (lower["label"] == 0).all()
    assert (lower["ret"] < 0).all()


def test_legacy_crossover_label_is_contemporaneous(bars):
    """The leak, asserted explicitly so it is documented behaviour.

    ``t_end == t`` is the machine-readable statement that this target predicts
    nothing. :func:`csl.diagnostics.leakage_report` keys off exactly this.
    """
    ls = legacy_crossover_signal(bars["close"])
    assert (ls.t_end == pd.Series(ls.frame.index, index=ls.frame.index)).all()
    assert ls.horizon == 0
