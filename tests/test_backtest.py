"""Backtester tests, built around hand-checkable arithmetic.

Each test pins one modelling choice — lag, cost, compounding — against a number
computed by hand, so a regression shows up as a wrong figure rather than a
plausible-looking curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csl.backtest import CostModel, compare, run_backtest
from csl.metrics import equity_curve, max_drawdown, sharpe_ratio


@pytest.fixture
def ramp():
    """Ten bars rising exactly 10% each, so returns are trivial to verify."""
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    return pd.Series(100.0 * 1.1 ** np.arange(10), index=idx)


def test_execution_lag_defers_the_first_fill(ramp):
    """A signal on bar 0 cannot earn bar 0's return — that price is already past."""
    signal = pd.Series(1.0, index=ramp.index)
    res = run_backtest(ramp, signal, costs=CostModel.free(), execution_lag=1)

    assert res.positions.iloc[0] == 0.0
    assert res.returns.iloc[0] == 0.0
    assert res.positions.iloc[1] == 1.0
    # Bar 1's return is the first one earned; bar 1 has a real 10% move.
    assert res.returns.iloc[1] == pytest.approx(0.10)


def test_zero_lag_is_refused(ramp):
    signal = pd.Series(1.0, index=ramp.index)
    with pytest.raises(ValueError, match="not observable"):
        run_backtest(ramp, signal, execution_lag=0)


def test_costs_are_charged_on_position_changes(ramp):
    """One entry at 15 bps, then no further trades."""
    signal = pd.Series(1.0, index=ramp.index)
    costs = CostModel(fee_bps=10.0, slippage_bps=5.0)
    res = run_backtest(ramp, signal, costs=costs, execution_lag=1)

    assert res.costs.sum() == pytest.approx(0.0015)
    assert (res.costs.iloc[2:] == 0.0).all(), "a constant position must not keep paying"


def test_round_trip_pays_twice(ramp):
    """In then out is two crossings of the spread."""
    signal = pd.Series([0, 1, 1, 1, 0, 0, 0, 0, 0, 0], index=ramp.index, dtype="float64")
    res = run_backtest(ramp, signal, costs=CostModel(fee_bps=10.0, slippage_bps=0.0))
    assert res.costs.sum() == pytest.approx(0.002)
    assert res.stats["n_trades"] == 2.0


def test_costs_can_flip_a_winner_into_a_loser():
    """The point of charging costs at all: a hyperactive signal on a flat market.

    The signal alternates every bar on a random walk with no drift, so gross P&L
    is noise around zero while 100 round trips at 15 bps is a certain loss.
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=200, freq="D")
    close = pd.Series(100.0 * np.exp(np.cumsum(rng.standard_normal(200) * 0.01)), index=idx)
    signal = pd.Series(np.tile([1.0, 0.0], 100), index=idx)

    gross = run_backtest(close, signal, costs=CostModel.free())
    net = run_backtest(close, signal, costs=CostModel(fee_bps=10.0, slippage_bps=5.0))

    assert net.stats["total_return"] < gross.stats["total_return"]
    assert net.stats["total_return"] < 0
    assert net.costs.sum() > 0.10  # >10% of equity burned on frictions alone


def test_flat_signal_earns_and_costs_nothing(ramp):
    signal = pd.Series(0.0, index=ramp.index)
    res = run_backtest(ramp, signal)
    assert res.returns.sum() == 0.0
    assert res.costs.sum() == 0.0
    assert res.equity.iloc[-1] == pytest.approx(1.0)
    assert res.stats["exposure"] == 0.0


def test_equity_compounds_rather_than_sums(ramp):
    """cumsum on returns overstates growth; assert the compounded value."""
    signal = pd.Series(1.0, index=ramp.index)
    res = run_backtest(ramp, signal, costs=CostModel.free())
    # Bar 0's return is undefined (no prior close), so the position is on for
    # bars 1..9 — nine 10% moves.
    assert res.equity.iloc[-1] == pytest.approx(1.1**9)
    # The cumsum shortcut would have reported 1 + 0.9 = 1.9 instead of 2.36.
    assert res.equity.iloc[-1] > 1.0 + res.returns.sum()


def test_shorts_are_clipped_unless_allowed(ramp):
    signal = pd.Series(-1.0, index=ramp.index)

    long_only = run_backtest(ramp, signal, costs=CostModel.free())
    assert (long_only.positions == 0.0).all()

    shorted = run_backtest(ramp, signal, costs=CostModel.free(), allow_short=True)
    assert shorted.positions.iloc[1] == -1.0
    assert shorted.returns.iloc[1] == pytest.approx(-0.10)


def test_leverage_cap_is_enforced(ramp):
    signal = pd.Series(5.0, index=ramp.index)
    res = run_backtest(ramp, signal, costs=CostModel.free(), max_leverage=2.0)
    assert res.positions.max() == 2.0


def test_fractional_positions_scale_returns(ramp):
    signal = pd.Series(0.5, index=ramp.index)
    res = run_backtest(ramp, signal, costs=CostModel.free())
    assert res.returns.iloc[1] == pytest.approx(0.05)


def test_benchmark_is_buy_and_hold_net_of_entry(ramp):
    signal = pd.Series(0.0, index=ramp.index)
    costs = CostModel(fee_bps=10.0, slippage_bps=5.0)
    res = run_backtest(ramp, signal, costs=costs)
    expected = 1.1**9 * (1 - 0.0015)
    assert res.benchmark_equity.iloc[-1] == pytest.approx(expected, rel=1e-6)


def test_nan_signal_is_rejected_rather_than_assumed_flat(ramp):
    signal = pd.Series([1.0, np.nan] * 5, index=ramp.index)
    with pytest.raises(ValueError, match="NaN"):
        run_backtest(ramp, signal)


def test_disjoint_index_is_rejected(ramp):
    signal = pd.Series(1.0, index=pd.date_range("2030-01-01", periods=10, freq="D"))
    with pytest.raises(ValueError, match="no timestamps"):
        run_backtest(ramp, signal)


def test_gross_returns_reconstruct_from_net_plus_costs(ramp):
    signal = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], index=ramp.index, dtype="float64")
    res = run_backtest(ramp, signal, costs=CostModel(fee_bps=20.0, slippage_bps=10.0))
    reconstructed = res.returns + res.costs
    pd.testing.assert_series_equal(res.gross_returns, reconstructed)


def test_to_dict_is_json_shaped(ramp):
    signal = pd.Series(1.0, index=ramp.index)
    payload = run_backtest(ramp, signal).to_dict()
    assert set(payload) == {"stats", "benchmark_stats", "meta", "series"}
    assert len(payload["series"]["timestamp"]) == len(payload["series"]["equity"])
    assert isinstance(payload["series"]["timestamp"][0], str)


def test_compare_adds_a_buy_and_hold_row(ramp):
    signal = pd.Series(1.0, index=ramp.index)
    table = compare({"always_long": run_backtest(ramp, signal, costs=CostModel.free())})
    assert "buy_and_hold" in table.index
    assert "always_long" in table.index


# --- metrics ---------------------------------------------------------------


def test_max_drawdown_matches_a_hand_calculation():
    # +100%, then -50% back to the start, then flat.
    returns = pd.Series([0.0, 1.0, -0.5, 0.0])
    assert max_drawdown(returns) == pytest.approx(-0.5)


def test_equity_curve_uses_cumprod():
    returns = pd.Series([0.1, 0.1])
    assert equity_curve(returns).iloc[-1] == pytest.approx(1.21)


def test_sharpe_of_constant_returns_is_undefined():
    assert np.isnan(sharpe_ratio(pd.Series([0.01] * 50), bars_per_year=365))


def test_sharpe_scales_with_the_annualisation_factor():
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.standard_normal(500) * 0.01 + 0.0005)
    daily = sharpe_ratio(returns, bars_per_year=365)
    hourly = sharpe_ratio(returns, bars_per_year=365 * 24)
    assert hourly == pytest.approx(daily * np.sqrt(24), rel=1e-9)
