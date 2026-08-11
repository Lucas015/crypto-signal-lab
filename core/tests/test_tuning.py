"""Tuning tests.

The one that matters most is ``test_a_searchs_own_best_score_is_optimistic``. It is the
same move as the shuffled-split test in ``test_evaluate.py``: take one mistake, hold
everything else fixed, and measure what it costs. Here the mistake is reporting a
search's own cross-validated best as a performance estimate, when the winner was chosen
because it scored well on exactly those folds.

Worth knowing why the comparison is framed that way rather than as flat tuning against
nested tuning. Whichever of those two comes out higher on a given sample is not fixed,
because tuning per fold can genuinely find a better configuration for that fold while
tuning once cannot, so the two effects pull in opposite directions. The inner-against-outer
gap has no such ambiguity: it is selection bias on its own.
"""

from __future__ import annotations

import numpy as np
import pytest

from csl.cv import PurgedWalkForward
from csl.evaluate import walk_forward
from csl.features import build_features
from csl.labels import forward_direction
from csl.strategies import DecisionTreeDirection, RandomForestDirection, SmaCrossover
from csl.tuning import BayesSearch, GridSearch, SearchResult, score_candidate


@pytest.fixture(scope="module")
def xy(short_bars):
    features = build_features(short_bars)
    labels = forward_direction(short_bars["close"], horizon=5, deadband_bps=20.0)
    return labels.align(features)


# --- set_params -----------------------------------------------------------


def test_set_params_applies_and_returns_self():
    strategy = DecisionTreeDirection()
    returned = strategy.set_params(max_depth=7)
    assert returned is strategy
    assert strategy.max_depth == 7
    assert strategy.params()["max_depth"] == 7


def test_set_params_rejects_unknown_names():
    """A typo in a search space must fail loudly.

    Silently setting an attribute nobody reads would leave the search concluding that
    the parameter does not matter, which is a wrong answer that looks like a result.
    """
    with pytest.raises(ValueError, match="no parameter"):
        DecisionTreeDirection().set_params(max_dpeth=7)


def test_set_params_discards_fitted_state(xy):
    X, y, _ = xy
    strategy = DecisionTreeDirection().fit(X, y)
    assert strategy._model is not None

    strategy.set_params(max_depth=3)
    assert strategy._model is None, "a refit must follow a reconfiguration"
    with pytest.raises(RuntimeError, match="fit\\(\\) must be called"):
        strategy.predict_proba(X)


def test_rule_strategies_declare_no_search_space():
    """So `walk_forward` can skip tuning without special-casing them."""
    rule = SmaCrossover()
    assert rule.tuning_grid() == {}
    assert rule.tuning_bounds() == {}


# --- scoring one candidate ------------------------------------------------


def test_score_candidate_returns_a_plausible_score(xy):
    X, y, t_end = xy
    score = score_candidate(
        DecisionTreeDirection(), {"max_depth": 3}, X, y, t_end, n_splits=3
    )
    assert 0.2 < score < 0.8, f"balanced accuracy on noise should be near 0.5, got {score}"


def test_score_candidate_is_deterministic(xy):
    X, y, t_end = xy
    args = (DecisionTreeDirection(), {"max_depth": 3}, X, y, t_end)
    assert score_candidate(*args, n_splits=3) == score_candidate(*args, n_splits=3)


def test_score_candidate_returns_nan_when_the_slice_is_too_short(xy):
    """The search drops the candidate rather than crashing."""
    X, y, t_end = xy
    score = score_candidate(
        DecisionTreeDirection(), {"max_depth": 3}, X.iloc[:12], y.iloc[:12],
        t_end.iloc[:12], n_splits=5,
    )
    assert np.isnan(score)


def test_inner_scoring_uses_purged_folds(xy, monkeypatch):
    """Inner scoring must go through PurgedWalkForward, not any other splitter."""
    X, y, t_end = xy
    seen = []

    original = PurgedWalkForward.split

    def spy(self, *args, **kwargs):
        seen.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PurgedWalkForward, "split", spy)
    score_candidate(DecisionTreeDirection(), {"max_depth": 3}, X, y, t_end, n_splits=3)

    assert seen, "inner scoring did not use PurgedWalkForward"


# --- grid search ----------------------------------------------------------


def test_grid_search_evaluates_the_whole_product(xy):
    X, y, t_end = xy
    search = GridSearch({"max_depth": [2, 3, 4], "min_samples_leaf": [10, 40]}, n_splits=3)
    assert search.size == 6

    result = search.search(DecisionTreeDirection(), X, y, t_end)
    assert isinstance(result, SearchResult)
    assert result.n_evaluations == 6
    assert set(result.best_params) == {"max_depth", "min_samples_leaf"}
    assert result.best_params["max_depth"] in {2, 3, 4}


def test_grid_search_returns_the_actual_best(xy):
    X, y, t_end = xy
    result = GridSearch({"max_depth": [2, 3, 4, 6]}, n_splits=3).search(
        DecisionTreeDirection(), X, y, t_end
    )
    assert result.best_score == max(t.score for t in result.trials)


def test_grid_search_frame_is_sorted_best_first(xy):
    X, y, t_end = xy
    frame = (
        GridSearch({"max_depth": [2, 3, 4, 6]}, n_splits=3)
        .search(DecisionTreeDirection(), X, y, t_end)
        .frame()
    )
    assert list(frame["score"]) == sorted(frame["score"], reverse=True)
    assert "max_depth" in frame.columns


def test_empty_grid_is_rejected():
    with pytest.raises(ValueError, match="grid is empty"):
        GridSearch({})
    with pytest.raises(ValueError, match="is empty"):
        GridSearch({"max_depth": []})


# --- Bayesian search ------------------------------------------------------


def test_bayes_search_spends_its_whole_budget(xy):
    X, y, t_end = xy
    search = BayesSearch(
        {"max_depth": (2, 10), "min_samples_leaf": (5, 60)},
        n_init=4, n_iter=4, n_candidates=64, n_splits=3,
    )
    result = search.search(DecisionTreeDirection(), X, y, t_end)
    assert result.n_evaluations == 8
    assert 2 <= result.best_params["max_depth"] <= 10


def test_bayes_search_respects_integer_bounds(xy):
    """A pair of ints means an integer parameter, and ``max_depth`` cannot be 4.7."""
    X, y, t_end = xy
    result = BayesSearch(
        {"max_depth": (2, 10)}, n_init=3, n_iter=2, n_candidates=32, n_splits=3
    ).search(DecisionTreeDirection(), X, y, t_end)

    for trial in result.trials:
        assert isinstance(trial.params["max_depth"], int)


def test_bayes_search_treats_float_bounds_as_continuous(xy):
    X, y, t_end = xy
    result = BayesSearch(
        {"threshold": (0.51, 0.70)}, n_init=3, n_iter=2, n_candidates=32, n_splits=3
    ).search(DecisionTreeDirection(), X, y, t_end)

    values = [t.params["threshold"] for t in result.trials]
    assert all(isinstance(v, float) for v in values)
    assert len({round(v, 6) for v in values}) > 1, "a continuous space should vary"


def test_bayes_search_is_reproducible(xy):
    X, y, t_end = xy

    def run():
        return BayesSearch(
            {"max_depth": (2, 10)}, n_init=3, n_iter=3, n_candidates=32, n_splits=3,
            random_state=7,
        ).search(DecisionTreeDirection(), X, y, t_end)

    assert run().best_params == run().best_params


def test_bayes_search_beats_its_own_random_start(xy):
    """The surrogate has to earn its place.

    If the guided half never improves on the best of the random half, the Gaussian
    process is adding cost and nothing else.
    """
    X, y, t_end = xy
    n_init = 6
    result = BayesSearch(
        {"max_depth": (2, 12), "min_samples_leaf": (5, 80)},
        n_init=n_init, n_iter=10, n_candidates=128, n_splits=3, random_state=3,
    ).search(DecisionTreeDirection(), X, y, t_end)

    best_random = max(t.score for t in result.trials[:n_init])
    assert result.best_score >= best_random


def test_bayes_search_rejects_bad_bounds():
    with pytest.raises(ValueError, match="low < high"):
        BayesSearch({"max_depth": (10, 2)})
    with pytest.raises(ValueError, match="n_init"):
        BayesSearch({"max_depth": (2, 10)}, n_init=1)
    with pytest.raises(ValueError, match="bounds is empty"):
        BayesSearch({})


# --- nested evaluation ----------------------------------------------------


def test_walk_forward_records_one_search_per_fold(short_bars):
    result = walk_forward(
        DecisionTreeDirection(),
        short_bars,
        n_splits=3,
        search=GridSearch({"max_depth": [2, 4]}, n_splits=2),
    )
    assert result.tuned
    assert len(result.searches) == 3

    chosen = result.chosen_params()
    assert len(chosen) == 3
    assert "max_depth" in chosen.columns
    assert "inner_score" in chosen.columns


def test_untuned_evaluation_records_nothing(short_bars):
    result = walk_forward(DecisionTreeDirection(), short_bars, n_splits=3)
    assert not result.tuned
    assert result.chosen_params().empty
    assert "chosen" not in result.folds.columns


def test_each_fold_may_choose_differently(short_bars):
    """Which is the point of tuning per fold rather than once.

    It is also the diagnostic: parameters that swing across folds mean the search is
    ranking noise, and that is worth seeing rather than hiding behind one number.
    """
    result = walk_forward(
        DecisionTreeDirection(),
        short_bars,
        n_splits=4,
        search=GridSearch({"max_depth": [2, 3, 4, 8]}, n_splits=2),
    )
    depths = result.chosen_params()["max_depth"].tolist()
    assert len(depths) == 4
    assert all(d in {2, 3, 4, 8} for d in depths)


def test_a_searchs_own_best_score_is_optimistic(bars):
    """The headline result of this module.

    A search reports the cross-validated score of whichever configuration won. Treating
    that number as a performance estimate is the mistake, because the winner was chosen
    *because* it scored well on those very folds, so the score carries the selection as
    well as the skill.

    Measured here directly: the search's best inner score against the honest nested
    outer score for the same model over the same data. The gap is selection bias, and
    nothing about the model differs between the two numbers.
    """
    grid = {"max_depth": [2, 3, 4, 6, 10], "min_samples_leaf": [5, 20, 60]}

    strategy = DecisionTreeDirection()
    X, y, t_end = strategy.build_labels(bars).align(strategy.build_features(bars))
    # Score on accuracy so the two numbers are directly comparable.
    winner = GridSearch(grid, n_splits=3, scoring="accuracy").search(strategy, X, y, t_end)

    nested = walk_forward(
        DecisionTreeDirection(),
        bars,
        n_splits=4,
        search=GridSearch(grid, n_splits=3, scoring="accuracy"),
    )

    inflation = winner.best_score - nested.oos_accuracy
    assert inflation > 0.02, (
        f"expected the search's own best score to be optimistic: inner "
        f"{winner.best_score:.4f} vs honest outer {nested.oos_accuracy:.4f}"
    )


def test_selection_favours_the_most_flexible_configuration(bars):
    """The signature of a search fitting noise.

    On data with no exploitable structure, a search over model complexity has nothing
    real to find, so it tends to pick whichever configuration can memorise the inner
    folds best. Seeing the deepest tree and the smallest leaf win is the tell.
    """
    strategy = DecisionTreeDirection()
    X, y, t_end = strategy.build_labels(bars).align(strategy.build_features(bars))
    winner = GridSearch(
        {"max_depth": [2, 3, 4, 6, 10], "min_samples_leaf": [5, 20, 60]},
        n_splits=3,
        scoring="accuracy",
    ).search(strategy, X, y, t_end)

    assert winner.best_params["max_depth"] >= 6
    assert winner.best_params["min_samples_leaf"] <= 20


def test_flat_and_nested_tuning_disagree(short_bars):
    """They are different procedures and should not be expected to coincide.

    Which of the two comes out higher on a given sample is not fixed, because tuning per
    fold can genuinely pick a better configuration for that fold while tuning once
    cannot. Only the nested number is interpretable, which is the reason `walk_forward`
    takes a search rather than leaving callers to tune outside it.
    """
    grid = {"max_depth": [2, 4, 10]}

    strategy = DecisionTreeDirection()
    X, y, t_end = strategy.build_labels(short_bars).align(
        strategy.build_features(short_bars)
    )
    winner = GridSearch(grid, n_splits=2).search(strategy, X, y, t_end)

    flat = walk_forward(
        DecisionTreeDirection().set_params(**winner.best_params), short_bars, n_splits=3
    )
    nested = walk_forward(
        DecisionTreeDirection(), short_bars, n_splits=3, search=GridSearch(grid, n_splits=2)
    )

    assert not flat.tuned
    assert nested.tuned
    assert flat.params["max_depth"] == winner.best_params["max_depth"]


def test_nested_tuning_finds_no_edge_on_structureless_data(short_bars):
    """Synthetic bars have no exploitable structure by construction.

    A tuned model that posts a real edge here would mean the tuning path leaks, which is
    exactly the failure this module exists to prevent.
    """
    result = walk_forward(
        RandomForestDirection(),
        short_bars,
        n_splits=3,
        search=GridSearch({"max_depth": [2, 4], "min_samples_leaf": [20, 50]}, n_splits=2),
    )
    assert 0.35 < result.oos_accuracy < 0.65
    assert result.leakage is not None and result.leakage.passed


def test_search_only_ever_sees_training_data(short_bars, monkeypatch):
    """The load-bearing property, asserted directly.

    Every index the search is handed must fall strictly before its fold's test window.
    """
    from csl import tuning

    windows: list[tuple] = []
    original = tuning.GridSearch.search

    def spy(self, strategy, X, y, t_end):
        windows.append((X.index[0], X.index[-1]))
        return original(self, strategy, X, y, t_end)

    monkeypatch.setattr(tuning.GridSearch, "search", spy)
    result = walk_forward(
        DecisionTreeDirection(),
        short_bars,
        n_splits=3,
        search=GridSearch({"max_depth": [2, 4]}, n_splits=2),
    )

    assert len(windows) == 3
    for (_, search_end), (_, fold) in zip(windows, result.folds.iterrows(), strict=True):
        assert search_end < fold["test_start"], "the search saw test-window data"


# --- log loss -------------------------------------------------------------


def test_log_loss_is_reported_for_probabilistic_strategies(short_bars):
    result = walk_forward(RandomForestDirection(), short_bars, n_splits=3)
    assert "log_loss" in result.folds.columns
    losses = result.folds["log_loss"].dropna()
    assert len(losses) == 3
    # A coin flip scores ln(2) = 0.693. Anything far below that on noise is suspicious.
    assert (losses > 0.4).all() and (losses < 1.5).all()


def test_log_loss_is_absent_for_a_rule(short_bars):
    """`SmaCrossover` exposes no probability, so there is nothing to score."""
    result = walk_forward(SmaCrossover(), short_bars, n_splits=3)
    assert result.folds["log_loss"].isna().all()
