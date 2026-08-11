"""End-to-end walk-forward tests.

The important assertion in this file is
``test_honest_forest_accuracy_is_unremarkable``: on data with no exploitable
structure, the harness must report ~50% accuracy. A harness that flatters a model
on synthetic noise will flatter it on real prices too, and the whole exercise
becomes decorative.
"""

from __future__ import annotations

import pandas as pd
import pytest

from csl.backtest import CostModel
from csl.data import synthetic_ohlcv
from csl.evaluate import compare_strategies, walk_forward
from csl.strategies import (
    LeakyForestDemo,
    RandomForestDirection,
    SmaCrossover,
    available_strategies,
    get_strategy,
)


@pytest.fixture(scope="module")
def crossover_result(bars):
    return walk_forward(SmaCrossover(), bars, n_splits=4)


def test_walk_forward_runs_the_requested_number_of_folds(crossover_result):
    assert len(crossover_result.folds) == 4


def test_oos_signal_covers_only_test_periods(bars, crossover_result):
    """No reported P&L may come from a period the model trained on."""
    folds = crossover_result.folds
    assert crossover_result.oos_signal.index.min() == folds["test_start"].iloc[0]
    assert crossover_result.oos_signal.index.max() == folds["test_end"].iloc[-1]
    # The first fold's training window is excluded entirely.
    assert crossover_result.oos_signal.index.min() > folds["train_start"].iloc[0]


def test_oos_signal_has_no_duplicate_timestamps(crossover_result):
    assert not crossover_result.oos_signal.index.has_duplicates


def test_fold_windows_do_not_overlap(crossover_result):
    folds = crossover_result.folds
    for i in range(len(folds) - 1):
        assert folds["test_end"].iloc[i] < folds["test_start"].iloc[i + 1]


def test_purged_column_reports_real_removals(bars):
    result = walk_forward(RandomForestDirection(horizon=10), bars, n_splits=4)
    assert (result.folds["purged"] > 0).all(), "a 10-bar horizon must purge every fold"


def test_honest_forest_accuracy_is_unremarkable(bars):
    """~50% on structureless data. Anything near 90% means the harness leaks."""
    result = walk_forward(RandomForestDirection(horizon=5, deadband_bps=20.0), bars, n_splits=4)
    assert result.leakage is not None and result.leakage.passed
    assert 0.40 < result.oos_accuracy < 0.65, (
        f"out-of-sample accuracy {result.oos_accuracy:.3f} on synthetic noise — "
        "the evaluation harness is leaking"
    )


def test_leaky_demo_stays_broken_and_stays_flagged(bars):
    """Guards the demonstration itself.

    The leaky baseline must keep scoring implausibly well *and* keep tripping the
    detector. If someone "fixes" it, the repo loses the contrast it is built on,
    and this test says so.
    """
    result = walk_forward(LeakyForestDemo(), bars, n_splits=4)
    assert result.oos_accuracy > 0.80, "the leaky demo should score implausibly well"
    assert result.leakage is not None and not result.leakage.passed
    assert "leaky by design" in str(result.params["WARNING"])


def test_high_accuracy_does_not_imply_profit(bars):
    """The lesson of the whole exercise, as an executable assertion.

    The leaky model's accuracy dwarfs the honest one's. Its risk-adjusted return
    does not — because reproducing a contemporaneous indicator tells you nothing
    about the next bar.
    """
    leaky = walk_forward(LeakyForestDemo(), bars, n_splits=4)
    honest = walk_forward(SmaCrossover(), bars, n_splits=4, costs=CostModel())

    assert leaky.oos_accuracy > honest.oos_accuracy + 0.20
    # 95% "accurate" and it does not clear a plain rule by any useful margin.
    assert leaky.backtest.stats["sharpe"] < honest.backtest.stats["sharpe"] + 1.0


def test_no_strategy_beats_buy_and_hold_on_pure_noise(bars):
    """Synthetic data has no signal, so nothing should look impressive after costs.

    This is the null-hypothesis check: if a strategy posts a Sharpe above ~1 here,
    the result came from the harness, not the market.
    """
    table, _ = compare_strategies(
        {"crossover": SmaCrossover(), "forest": RandomForestDirection()},
        bars,
        n_splits=4,
        costs=CostModel(),
    )
    assert table.loc["crossover", "sharpe"] < 1.0
    assert table.loc["forest", "sharpe"] < 1.0


def test_compare_table_carries_buy_and_hold_and_a_leak_flag(bars):
    table, results = compare_strategies(
        {"honest": RandomForestDirection(), "leaky": LeakyForestDemo()},
        bars,
        n_splits=4,
    )
    assert "buy_and_hold" in table.index
    assert table.loc["leaky", "leakage_flagged"] == 1.0
    assert table.loc["honest", "leakage_flagged"] == 0.0
    assert set(results) == {"honest", "leaky"}


def test_costs_reduce_reported_performance(bars):
    strategy = SmaCrossover()
    gross = walk_forward(strategy, bars, n_splits=4, costs=CostModel.free())
    net = walk_forward(strategy, bars, n_splits=4, costs=CostModel(fee_bps=25, slippage_bps=15))
    assert net.backtest.stats["total_return"] < gross.backtest.stats["total_return"]


def test_refitting_per_fold_does_not_accumulate_state(bars):
    """Each fold must train from scratch; leftover state is silent leakage."""
    strategy = RandomForestDirection(n_estimators=50)
    walk_forward(strategy, bars, n_splits=3)
    first = strategy.feature_importances().copy()

    other = synthetic_ohlcv(n=1500, seed=99)
    walk_forward(strategy, other, n_splits=3)
    second = strategy.feature_importances()

    assert not first.equals(second), "the model kept state from the previous run"


def test_rolling_window_evaluation_works(bars):
    result = walk_forward(SmaCrossover(), bars, n_splits=4, train_size=250)
    assert (result.folds["n_train"] <= 250).all()


def test_headline_reports_excess_over_holding(crossover_result):
    headline = crossover_result.headline()
    expected = (
        crossover_result.backtest.stats["sharpe"]
        - crossover_result.backtest.benchmark_stats["sharpe"]
    )
    assert headline["excess_sharpe_vs_hold"] == pytest.approx(expected)


def test_result_repr_surfaces_a_leak(bars):
    assert "LEAKAGE DETECTED" in str(walk_forward(LeakyForestDemo(), bars, n_splits=3))


def test_meta_records_the_label_used(crossover_result):
    assert crossover_result.meta["label"].startswith("forward_direction")
    assert crossover_result.meta["label_horizon"] == 1


# --- registry --------------------------------------------------------------


def test_builtin_strategies_are_registered():
    assert {"sma_crossover", "rf_direction", "rf_leaky_demo"} <= set(available_strategies())


def test_registry_lookup_round_trips():
    assert get_strategy("sma_crossover") is SmaCrossover


def test_unknown_strategy_lists_the_valid_ones():
    with pytest.raises(KeyError, match="registered"):
        get_strategy("does_not_exist")


@pytest.mark.parametrize("name", sorted(available_strategies()))
def test_every_strategy_completes_a_walk_forward(name, short_bars):
    """Contract test — a contributed strategy must survive the standard harness."""
    result = walk_forward(get_strategy(name)(), short_bars, n_splits=3)
    assert len(result.folds) == 3
    assert isinstance(result.oos_signal, pd.Series)
    assert result.oos_signal.notna().all()
    assert result.backtest.positions.abs().max() <= 1.0
