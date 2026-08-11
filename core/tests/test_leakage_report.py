"""The headline regression test: reproduce the textbook result, then flag it.

``test_textbook_setup_is_flagged`` is the reason this repo exists. It builds the
exact configuration from the standard lesson — features containing the moving
averages, target being the contemporaneous SMA crossover — shows that it scores in
the nineties, and asserts the detector calls it out.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from csl.diagnostics import CausalityViolation, leakage_report
from csl.features import build_features
from csl.labels import forward_direction, legacy_crossover_signal


def test_textbook_setup_is_flagged(bars):
    """The classic 94% result, reproduced and then caught."""
    features = build_features(bars)
    leaky = legacy_crossover_signal(bars["close"], short_window=10, long_window=60)
    X, y, t_end = leaky.align(features)

    # First, confirm we really did reproduce the textbook number — including its
    # shuffled split, which is itself part of the original mistake.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1)
    model = RandomForestClassifier(n_estimators=80, max_depth=10, random_state=0).fit(X_tr, y_tr)
    accuracy = model.score(X_te, y_te)
    assert accuracy > 0.90, (
        f"expected to reproduce the inflated textbook accuracy, got {accuracy:.3f}"
    )

    # Now the point: it is detectable without a human noticing.
    report = leakage_report(X, y, t_end)
    assert not report.passed
    checks = {f.check for f in report.critical}
    assert "contemporaneous_label" in checks
    assert "single_feature_reproduces_label" in checks

    with pytest.raises(CausalityViolation, match="leakage detected"):
        report.raise_if_failed()


def test_the_culprit_feature_is_named(bars):
    """A useful report says *which* column is the label in disguise."""
    features = build_features(bars)
    leaky = legacy_crossover_signal(bars["close"], short_window=10, long_window=60)
    X, y, t_end = leaky.align(features)

    report = leakage_report(X, y, t_end)
    finding = next(f for f in report.critical if f.check == "single_feature_reproduces_label")
    # sma_gap_10_60 > 0 *is* the label, so it must top the list.
    assert "sma_gap_10_60" in finding.detail["accuracies"]
    assert finding.detail["accuracies"]["sma_gap_10_60"] > 0.98


def test_honest_setup_passes(bars):
    """The same features against a genuine forward label must come back clean."""
    features = build_features(bars)
    honest = forward_direction(bars["close"], horizon=5, deadband_bps=20.0)
    X, y, t_end = honest.align(features)

    report = leakage_report(X, y, t_end)
    assert report.passed, f"false positive on an honest setup:\n{report}"


def test_report_notes_class_imbalance(bars):
    """Accuracy is meaningless without the majority-class baseline beside it."""
    features = build_features(bars)
    honest = forward_direction(bars["close"], horizon=1)
    X, y, t_end = honest.align(features)

    report = leakage_report(X, y, t_end)
    balance = next(f for f in report.findings if f.check == "class_balance")
    assert 0.4 < balance.detail["majority_share"] < 0.8


def test_report_rejects_nan_input(bars):
    features = build_features(bars, dropna=False)
    honest = forward_direction(bars["close"], horizon=1)
    X = features.reindex(honest.frame.index)
    with pytest.raises(ValueError, match="contains NaN"):
        leakage_report(X, honest.label)


def test_single_class_label_is_reported_not_crashed(bars):
    features = build_features(bars)
    y = pd.Series(1, index=features.index, dtype="int8")
    report = leakage_report(features, y)
    assert not report.passed
    assert report.critical[0].check == "class_balance"
