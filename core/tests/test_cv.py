"""Splitter tests. The invariants here are what stop leakage at fold boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csl.cv import PurgedKFold, PurgedWalkForward
from csl.features import build_features
from csl.labels import forward_direction


@pytest.fixture(scope="module")
def xy(bars):
    features = build_features(bars)
    labels = forward_direction(bars["close"], horizon=10)
    return labels.align(features)


def test_walk_forward_train_always_precedes_test(xy):
    X, _, t_end = xy
    cv = PurgedWalkForward(n_splits=5, t_end=t_end)
    for train, test in cv.split(X):
        assert train.max() < test.min(), "training data must lie strictly before the test window"


def test_walk_forward_purges_overlapping_labels(xy):
    """No training label may resolve at or after the test window opens.

    With a 10-bar horizon, the last 10 training bars would otherwise carry answers
    drawn from inside the test period.
    """
    X, _, t_end = xy
    cv = PurgedWalkForward(n_splits=5, t_end=t_end)
    for train, test in cv.split(X):
        test_start = X.index[test[0]]
        assert (t_end.iloc[train] < test_start).all()


def test_walk_forward_actually_removes_something(xy):
    """A purge that never fires is a purge that is not wired up."""
    X, _, t_end = xy
    cv = PurgedWalkForward(n_splits=5, t_end=t_end)
    for train, test in cv.split(X):
        unpurged = test[0]  # expanding window would run right up to the test set
        assert len(train) < unpurged, "expected the horizon overlap to be purged"


def test_walk_forward_test_folds_are_disjoint_and_chronological(xy):
    X, _, t_end = xy
    cv = PurgedWalkForward(n_splits=5, t_end=t_end)
    folds = [test for _, test in cv.split(X)]
    assert len(folds) == 5
    combined = np.concatenate(folds)
    assert len(set(combined)) == len(combined)
    for earlier, later in zip(folds[:-1], folds[1:], strict=True):
        assert earlier.max() < later.min()


def test_rolling_window_caps_training_size(xy):
    X, _, t_end = xy
    cv = PurgedWalkForward(n_splits=4, train_size=300, t_end=t_end)
    for train, _ in cv.split(X):
        assert len(train) <= 300


def test_expanding_window_grows(xy):
    X, _, t_end = xy
    cv = PurgedWalkForward(n_splits=4, t_end=t_end)
    sizes = [len(train) for train, _ in cv.split(X)]
    assert sizes == sorted(sizes)
    assert sizes[-1] > sizes[0]


def test_gap_adds_separation_on_top_of_purging(xy):
    X, _, t_end = xy
    plain = [len(tr) for tr, _ in PurgedWalkForward(n_splits=4, t_end=t_end).split(X)]
    gapped = [len(tr) for tr, _ in PurgedWalkForward(n_splits=4, gap=50, t_end=t_end).split(X)]
    assert all(g <= p for g, p in zip(gapped, plain, strict=True))
    assert sum(gapped) < sum(plain)


def test_missing_t_end_is_a_loud_error(xy):
    X, _, _ = xy
    with pytest.raises(ValueError, match="t_end is required"):
        list(PurgedWalkForward(n_splits=3).split(X))


def test_t_end_can_arrive_via_groups_for_sklearn_compat(xy):
    """So the splitter drops into cross_validate and GridSearchCV unchanged."""
    X, _, t_end = xy
    folds = list(PurgedWalkForward(n_splits=3).split(X, groups=t_end))
    assert len(folds) == 3


def test_misaligned_t_end_is_rejected(xy):
    X, _, t_end = xy
    with pytest.raises(ValueError, match="align them"):
        list(PurgedWalkForward(n_splits=3, t_end=t_end.iloc[:-5]).split(X))


def test_too_few_samples_explains_itself(bars):
    features = build_features(bars).iloc[:20]
    labels = forward_direction(bars["close"], horizon=1)
    X, _, t_end = labels.align(features)
    with pytest.raises(ValueError, match="too few|no training data"):
        list(PurgedWalkForward(n_splits=30, t_end=t_end).split(X))


# --- PurgedKFold -----------------------------------------------------------


def test_kfold_covers_every_sample_exactly_once(xy):
    X, _, t_end = xy
    folds = [test for _, test in PurgedKFold(n_splits=5, t_end=t_end).split(X)]
    combined = np.concatenate(folds)
    assert sorted(combined) == list(range(len(X)))


def test_kfold_purges_and_embargoes(xy):
    X, _, t_end = xy
    for train, test in PurgedKFold(n_splits=5, embargo_pct=0.02, t_end=t_end).split(X):
        test_start, test_end = X.index[test[0]], X.index[test[-1]]
        starts = pd.Series(X.index[train], index=None)
        # nothing overlapping the test window survived
        assert not ((t_end.iloc[train] >= test_start) & (starts.to_numpy() <= test_end)).any()


def test_kfold_embargo_costs_training_data(xy):
    X, _, t_end = xy
    none = sum(len(tr) for tr, _ in PurgedKFold(n_splits=5, embargo_pct=0.0, t_end=t_end).split(X))
    some = sum(len(tr) for tr, _ in PurgedKFold(n_splits=5, embargo_pct=0.05, t_end=t_end).split(X))
    assert some < none


def test_kfold_rejects_bad_embargo(xy):
    with pytest.raises(ValueError, match="embargo_pct"):
        PurgedKFold(n_splits=5, embargo_pct=1.5)


def test_n_splits_must_be_at_least_two():
    with pytest.raises(ValueError, match="n_splits"):
        PurgedWalkForward(n_splits=1)
