"""Feature tests: correctness against hand calculations, plus the scale-invariance
property that lets a model trained on 2019 prices run in 2026."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csl.features import (
    FEATURE_SPEC,
    atr,
    bollinger_position,
    build_features,
    ema,
    rolling_zscore,
    rsi,
    sma,
    stochastic,
)


def test_matrix_matches_its_spec(features):
    assert list(features.columns) == list(FEATURE_SPEC)


def test_matrix_has_no_nan_or_inf_after_warmup(features):
    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()


def test_warmup_rows_are_dropped_not_filled(bars):
    features = build_features(bars)
    # The 200-bar EMA is the binding constraint.
    assert features.index[0] >= bars.index[199]
    assert len(features) < len(bars)


def test_dropna_false_preserves_the_input_index(bars):
    features = build_features(bars, dropna=False)
    assert features.index.equals(bars.index)
    assert features.iloc[0].isna().all()


def test_features_are_scale_invariant(bars):
    """Doubling every price must not move a single feature.

    This is what makes the matrix usable across regimes. A model given raw price
    levels learns thresholds in dollars; those thresholds are meaningless once BTC
    trades at a different order of magnitude.
    """
    scaled = bars.copy()
    scaled[["open", "high", "low", "close"]] *= 2.0

    original = build_features(bars)
    doubled = build_features(scaled)
    common = original.index.intersection(doubled.index)

    # volume_z_20 is scale-invariant in volume, not in price, and price scaling
    # leaves volume untouched — so every column should match.
    pd.testing.assert_frame_equal(
        original.loc[common], doubled.loc[common], rtol=1e-9, atol=1e-9
    )


def test_bounded_features_stay_in_range(features):
    for col in ("rsi_14", "stoch_k_14", "stoch_d_14"):
        assert features[col].between(0.0, 1.0).all(), col


def test_sma_requires_a_full_window():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    out = sma(s, 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(2.0)


def test_ema_matches_the_recursive_definition():
    s = pd.Series(np.arange(1.0, 11.0))
    out = ema(s, 3)
    alpha = 2.0 / (3.0 + 1.0)
    # adjust=False runs y_t = alpha*x_t + (1-alpha)*y_{t-1} from the first
    # observation; min_periods only masks the first span-1 outputs, it does not
    # reseed the recursion.
    manual = s.iloc[0]
    for x in s.iloc[1:]:
        manual = alpha * x + (1 - alpha) * manual
    assert out.iloc[-1] == pytest.approx(manual, rel=1e-9)
    assert out.iloc[:2].isna().all()


def test_rsi_saturates_on_an_unbroken_rally():
    s = pd.Series(np.arange(1.0, 40.0))
    assert rsi(s, 14).dropna().iloc[-1] == pytest.approx(100.0)


def test_rsi_bottoms_out_on_an_unbroken_selloff():
    s = pd.Series(np.arange(40.0, 1.0, -1.0))
    assert rsi(s, 14).dropna().iloc[-1] == pytest.approx(0.0, abs=1e-9)


def test_stochastic_pins_to_the_window_extremes():
    close = pd.Series(np.arange(1.0, 21.0))
    k, _ = stochastic(close, close, close, window=5, smooth=3)
    # Rising monotonically, so the close is always the window high.
    assert k.dropna().iloc[-1] == pytest.approx(100.0)


def test_bollinger_position_is_half_at_the_midline():
    s = pd.Series([10.0] * 19 + [10.0])
    # Zero variance collapses the band; the guard must yield NaN, not inf.
    assert bollinger_position(s, 20).isna().iloc[-1]

    rng = np.random.default_rng(1)
    noisy = pd.Series(100 + rng.standard_normal(200))
    pos = bollinger_position(noisy, 20).dropna()
    assert pos.between(-1.0, 2.0).mean() > 0.99
    assert 0.3 < pos.mean() < 0.7


def test_atr_is_never_negative(bars):
    assert (atr(bars["high"], bars["low"], bars["close"], 14).dropna() >= 0).all()


def test_rolling_zscore_uses_only_trailing_data():
    s = pd.Series(np.arange(100.0))
    z = rolling_zscore(s, 10)
    # A perfect ramp has a constant trailing z-score.
    assert z.dropna().std() == pytest.approx(0.0, abs=1e-9)


def test_missing_columns_are_reported(bars):
    with pytest.raises(ValueError, match="missing required columns"):
        build_features(bars.drop(columns=["volume"]))


def test_unsorted_index_is_rejected(bars):
    with pytest.raises(ValueError, match="sorted ascending"):
        build_features(bars.iloc[::-1])


def test_duplicate_timestamps_are_rejected(bars):
    doubled = pd.concat([bars, bars.iloc[[-1]]])
    with pytest.raises(ValueError, match="duplicate timestamps"):
        build_features(doubled)


def test_unknown_interval_is_rejected(bars):
    with pytest.raises(ValueError, match="unknown interval"):
        build_features(bars, interval="3m")


def test_hourly_annualisation_raises_volatility(bars):
    """Same bars, different assumed frequency — vol must scale by sqrt(24)."""
    daily = build_features(bars, interval="1d")
    hourly = build_features(bars, interval="1h")
    common = daily.index.intersection(hourly.index)
    ratio = (hourly.loc[common, "vol_30"] / daily.loc[common, "vol_30"]).dropna()
    assert ratio.std() == pytest.approx(0.0, abs=1e-9)
    assert ratio.iloc[0] == pytest.approx(np.sqrt(24.0), rel=1e-9)
