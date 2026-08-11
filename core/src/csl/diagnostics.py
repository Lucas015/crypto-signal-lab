"""Automated leakage and causality checks.

The claim "this model is 94% accurate at predicting Bitcoin direction" is almost
always a leakage bug, and the bug is almost always invisible in the code that
reports the number. This module makes it visible mechanically, so the check runs
in CI instead of depending on someone noticing.

Three independent tests, catching three different failure modes:

:func:`future_perturbation_test`
    Rewrites every bar after time ``t`` and asserts the features at ``t`` do not
    move. Catches centred windows, ``bfill``, full-sample scalers, and any
    accidental ``shift(-1)``.

:func:`truncation_test`
    Recomputes features on history truncated at ``t`` and asserts row ``t``
    matches the full-sample computation. Catches expanding-window statistics
    that look causal but drift as more data arrives.

:func:`leakage_report`
    Given an assembled ``(X, y, t_end)``, looks for a label that is
    contemporaneous with its features, and for single features that reproduce
    the label almost perfectly. This is the check that flags the classic
    SMA-crossover target.

A model can pass all three and still be worthless. What it cannot do is pass all
three and post 94% accuracy — that combination does not occur on real price data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

__all__ = [
    "CausalityViolation",
    "Finding",
    "LeakageReport",
    "future_perturbation_test",
    "leakage_report",
    "truncation_test",
]

FeatureBuilder = Callable[[pd.DataFrame], pd.DataFrame]


class CausalityViolation(AssertionError):
    """Raised when a feature at time ``t`` responds to data after ``t``."""


@dataclass(frozen=True)
class Finding:
    """One diagnostic result."""

    check: str
    severity: str  # "critical" | "warning" | "info"
    message: str
    detail: dict[str, object] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.check}: {self.message}"


@dataclass
class LeakageReport:
    """Collected findings, with a single pass/fail on the critical ones."""

    findings: list[Finding] = field(default_factory=list)

    @property
    def critical(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "critical"]

    @property
    def passed(self) -> bool:
        """True when nothing critical was found."""
        return not self.critical

    def raise_if_failed(self) -> None:
        """Turn critical findings into an exception, for use in CI."""
        if not self.passed:
            joined = "\n".join(f"  - {f}" for f in self.critical)
            raise CausalityViolation(f"leakage detected:\n{joined}")

    def __str__(self) -> str:
        if not self.findings:
            return "leakage_report: no findings"
        head = "PASS" if self.passed else "FAIL"
        return f"leakage_report: {head}\n" + "\n".join(f"  {f}" for f in self.findings)


# --------------------------------------------------------------------------
# structural checks — do the features look into the future?
# --------------------------------------------------------------------------


def future_perturbation_test(
    build: FeatureBuilder,
    ohlcv: pd.DataFrame,
    *,
    probes: int = 5,
    shock: float = 1.5,
    tolerance: float = 1e-9,
    min_history: int = 250,
) -> None:
    """Assert that features at ``t`` are unaffected by prices after ``t``.

    The strongest available test of causality, and the cheapest to reason about:
    take a real OHLCV frame, multiply every bar after ``t`` by ``shock``,
    rebuild, and compare row ``t``. A causal feature cannot notice.

    Parameters
    ----------
    build:
        Callable taking an OHLCV frame and returning a feature frame indexed by
        a subset of the input index. ``dropna`` behaviour does not matter; only
        rows present in both runs are compared.
    probes:
        Number of cut points, spread evenly through the usable range.
    shock:
        Multiplier applied to future bars. Large enough that any leak shows up
        far outside floating-point noise.
    min_history:
        Bars reserved before the first probe, so features whose longest window is
        200 bars are warmed up. Raise this if you add a longer window.

    Raises
    ------
    CausalityViolation
        Naming the offending columns and the size of the discrepancy.
    """
    if shock <= 0 or shock == 1.0:
        raise ValueError("shock must be positive and != 1.0")
    n = len(ohlcv)
    if n < min_history + probes + 2:
        raise ValueError(
            f"need at least {min_history + probes + 2} bars to run this test, got {n}"
        )

    baseline = build(ohlcv)
    price_cols = [c for c in ("open", "high", "low", "close") if c in ohlcv.columns]

    for cut in np.linspace(min_history, n - 2, num=probes, dtype=int):
        t = ohlcv.index[cut]

        perturbed = ohlcv.copy()
        # Scaling all price columns together keeps high >= low >= 0 intact, so a
        # failure is a real leak rather than a reaction to malformed bars.
        perturbed.iloc[cut + 1 :, [perturbed.columns.get_loc(c) for c in price_cols]] *= shock
        if "volume" in perturbed.columns:
            perturbed.iloc[cut + 1 :, perturbed.columns.get_loc("volume")] *= shock

        candidate = build(perturbed)
        if t not in baseline.index or t not in candidate.index:
            continue

        a = baseline.loc[t]
        b = candidate.loc[t].reindex(a.index)
        delta = (a - b).abs()
        offenders = delta[delta > tolerance].dropna()

        if not offenders.empty:
            raise CausalityViolation(
                f"features at {t.date()} changed when only *later* bars were "
                f"modified, so they read the future. Offending columns and "
                f"absolute deltas:\n{offenders.sort_values(ascending=False).to_string()}"
            )


def truncation_test(
    build: FeatureBuilder,
    ohlcv: pd.DataFrame,
    *,
    probes: int = 5,
    tolerance: float = 1e-9,
    min_history: int = 250,
) -> None:
    """Assert features at ``t`` are identical whether or not later bars exist.

    This is the live-trading equivalence check: the value your model sees today
    must equal the value your backtest saw for the same bar a year from now. If
    they differ, every historical result was computed from a feature you could
    never have observed at the time.

    Complements :func:`future_perturbation_test` — perturbation catches features
    that *react* to future values, truncation catches features that depend on how
    much data exists at all (expanding means, full-sample quantiles).

    Raises
    ------
    CausalityViolation
    """
    n = len(ohlcv)
    if n < min_history + probes + 2:
        raise ValueError(
            f"need at least {min_history + probes + 2} bars to run this test, got {n}"
        )

    baseline = build(ohlcv)

    for cut in np.linspace(min_history, n - 2, num=probes, dtype=int):
        t = ohlcv.index[cut]
        candidate = build(ohlcv.iloc[: cut + 1])

        if t not in baseline.index or t not in candidate.index:
            continue

        a = baseline.loc[t]
        b = candidate.loc[t].reindex(a.index)
        delta = (a - b).abs()
        offenders = delta[delta > tolerance].dropna()

        if not offenders.empty:
            raise CausalityViolation(
                f"features at {t.date()} differ between the full series and a "
                f"series truncated at that bar, so they depend on data that did "
                f"not exist yet:\n{offenders.sort_values(ascending=False).to_string()}"
            )


# --------------------------------------------------------------------------
# statistical checks — is the label already in the feature matrix?
# --------------------------------------------------------------------------


def leakage_report(
    X: pd.DataFrame,
    y: pd.Series,
    t_end: pd.Series | None = None,
    *,
    single_feature_threshold: float = 0.90,
    matrix_threshold: float = 0.90,
    max_depth: int = 3,
) -> LeakageReport:
    """Look for a target that is already encoded in the features.

    Checks, in order of how often they catch something real:

    1. **Contemporaneous label.** If ``t_end[t] <= t`` for every row, the label
       resolves no later than the features that predict it. It is therefore a
       function of present information, not a forecast. This alone is enough to
       explain any accuracy figure.
    2. **Single-feature reproduction.** A depth-limited tree on *one* feature
       should not reproduce a genuine forward label. When it does, that feature
       and the label are two views of the same quantity.
    3. **Whole-matrix in-sample accuracy.** A shallow tree scoring near-perfectly
       in sample on price data is not learning a subtle relationship.
    4. **Class balance.** Reported as context: 85% accuracy against an 85/15
       split is a constant predictor, and the number means nothing without it.

    Parameters
    ----------
    single_feature_threshold, matrix_threshold:
        In-sample accuracies above these are flagged critical. Genuine forward
        direction labels on daily crypto bars sit near 0.50–0.56; anything past
        0.90 is structural.

    Returns
    -------
    LeakageReport. Call :meth:`LeakageReport.raise_if_failed` in a test.

    Notes
    -----
    Deliberately fits *in sample*. The question is not "does this generalise" but
    "is the answer already written on the page", and in-sample fit is the direct
    measurement of that.
    """
    report = LeakageReport()

    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows, y has {len(y)}")
    if X.empty:
        raise ValueError("X is empty")
    if X.isna().any().any():
        cols = X.columns[X.isna().any()].tolist()
        raise ValueError(f"X contains NaN in {cols}; drop or impute before diagnosing")

    n_classes = y.nunique()
    if n_classes < 2:
        report.findings.append(
            Finding(
                "class_balance",
                "critical",
                f"label has a single class ({y.iloc[0]!r}); nothing to learn",
            )
        )
        return report

    # --- 1. is the label forward-looking at all? -------------------------
    if t_end is not None:
        aligned = t_end.reindex(X.index)
        resolves_late = aligned > pd.Series(X.index, index=X.index)
        share_forward = float(resolves_late.mean())
        if share_forward == 0.0:
            report.findings.append(
                Finding(
                    "contemporaneous_label",
                    "critical",
                    "every label resolves at or before the bar it is attached to, so "
                    "it describes the present rather than predicting the future. Any "
                    "accuracy score here measures algebra, not skill.",
                    {"share_forward_looking": share_forward},
                )
            )
        elif share_forward < 0.99:
            report.findings.append(
                Finding(
                    "contemporaneous_label",
                    "warning",
                    f"only {share_forward:.1%} of labels resolve strictly after their "
                    "bar; the remainder leak.",
                    {"share_forward_looking": share_forward},
                )
            )

    # --- 4. baseline, computed first so it can be cited below ------------
    majority = float(y.value_counts(normalize=True).max())
    dummy = DummyClassifier(strategy="most_frequent").fit(X, y)
    baseline_acc = float(dummy.score(X, y))
    report.findings.append(
        Finding(
            "class_balance",
            "info",
            f"majority class is {majority:.1%} of rows — any accuracy at or below "
            f"{baseline_acc:.3f} is worse than a constant prediction.",
            {"majority_share": majority, "baseline_accuracy": baseline_acc},
        )
    )

    # --- 2. can one feature alone reproduce the label? -------------------
    culprits: dict[str, float] = {}
    for col in X.columns:
        tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
        tree.fit(X[[col]], y)
        acc = float(tree.score(X[[col]], y))
        if acc >= single_feature_threshold:
            culprits[col] = acc

    if culprits:
        ranked = dict(sorted(culprits.items(), key=lambda kv: -kv[1]))
        worst, worst_acc = next(iter(ranked.items()))
        report.findings.append(
            Finding(
                "single_feature_reproduces_label",
                "critical",
                f"a depth-{max_depth} tree on {worst!r} alone reproduces the label "
                f"with {worst_acc:.3f} in-sample accuracy. That feature and the label "
                f"are the same quantity. Affected: {list(ranked)}",
                {"accuracies": ranked},
            )
        )

    # --- 3. whole-matrix in-sample fit ----------------------------------
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
    tree.fit(X, y)
    matrix_acc = float(tree.score(X, y))
    if matrix_acc >= matrix_threshold:
        report.findings.append(
            Finding(
                "matrix_reproduces_label",
                "critical",
                f"a depth-{max_depth} tree on the full matrix scores {matrix_acc:.3f} "
                "in sample. Price data does not admit that; the label is encoded in "
                "the features.",
                {"in_sample_accuracy": matrix_acc, "baseline": baseline_acc},
            )
        )
    else:
        report.findings.append(
            Finding(
                "matrix_reproduces_label",
                "info",
                f"depth-{max_depth} in-sample accuracy {matrix_acc:.3f} vs "
                f"{baseline_acc:.3f} baseline — consistent with a genuine forward label.",
                {"in_sample_accuracy": matrix_acc, "baseline": baseline_acc},
            )
        )

    return report
