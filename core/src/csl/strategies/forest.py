"""Random forest on a forward-looking direction label.

The honest version of the exercise. Same model family as the textbook example,
same feature vocabulary, but:

* the target is the *future* return's sign, not the present crossover state,
* small moves inside a configurable deadband are dropped rather than forced into
  a class, because they are unprofitable after costs and only add label noise,
* the position is sized from predicted probability, so a 0.51 forecast does not
  produce the same bet as a 0.95 one,
* scaling — where used — is fitted inside the fold, never on the full sample.

Expect out-of-sample accuracy in the low fifties. That is what this problem
actually offers; a number in the nineties means the label leaked.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from csl.features import build_features
from csl.labels import LabelSet, forward_direction
from csl.strategies.base import Strategy, register

__all__ = ["RandomForestDirection"]


@register("rf_direction")
class RandomForestDirection(Strategy):
    """Random forest predicting the sign of the forward return.

    Parameters
    ----------
    horizon:
        Bars ahead the label looks. Longer horizons are easier to predict and
        cheaper to trade, but hold risk longer.
    deadband_bps:
        Training bars whose forward move is smaller than this are dropped. The
        default 20 bps is roughly one round trip at retail cost — below that, a
        correct call still loses money.
    threshold:
        Minimum predicted probability of "up" required to hold a position.
        Raising it trades less often and pays less in fees.
    size_by_confidence:
        When True, the position scales linearly from 0 at ``threshold`` to 1 at
        certainty, instead of switching between 0 and 1. Reduces turnover and the
        cost drag that comes with it.
    n_estimators, max_depth, min_samples_leaf, max_features:
        Passed to :class:`~sklearn.ensemble.RandomForestClassifier`. The defaults
        are deliberately conservative — a deep forest on 1,500 noisy daily bars
        memorises the training fold, and walk-forward evaluation will show it.
    random_state:
        Seeded so fold results are reproducible.

    Notes
    -----
    No feature scaling. Trees are invariant to monotone transforms of individual
    features, so a scaler buys nothing here and is a standing leak risk if anyone
    later fits it outside the fold.
    """

    def __init__(
        self,
        *,
        horizon: int = 5,
        deadband_bps: float = 20.0,
        threshold: float = 0.55,
        size_by_confidence: bool = True,
        n_estimators: int = 300,
        max_depth: int | None = 4,
        min_samples_leaf: int = 20,
        max_features: str | float = "sqrt",
        class_weight: str | None = "balanced",
        random_state: int = 42,
        interval: str = "1d",
    ) -> None:
        if not 0.5 <= threshold < 1.0:
            raise ValueError(
                f"threshold must be in [0.5, 1.0), got {threshold}. Below 0.5 the "
                "strategy would hold a position it expects to lose on."
            )
        self.horizon = horizon
        self.deadband_bps = deadband_bps
        self.threshold = threshold
        self.size_by_confidence = size_by_confidence
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.random_state = random_state
        self.interval = interval
        self._model: RandomForestClassifier | None = None
        self._columns: list[str] | None = None

    # -- interface --------------------------------------------------------

    def build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        return build_features(ohlcv, interval=self.interval)

    def build_labels(self, ohlcv: pd.DataFrame) -> LabelSet:
        return forward_direction(
            ohlcv["close"], horizon=self.horizon, deadband_bps=self.deadband_bps
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RandomForestDirection:
        # Rebuilt from scratch each call; the harness refits per fold and must not
        # inherit anything from the previous one.
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._columns = list(X.columns)
        self._model.fit(X, y)
        return self

    def predict_signal(self, X: pd.DataFrame) -> pd.Series:
        proba = self.predict_proba(X)
        if self.size_by_confidence:
            # Linear ramp: 0 at the threshold, 1 at certainty.
            span = 1.0 - self.threshold
            size = ((proba - self.threshold) / span).clip(lower=0.0, upper=1.0)
        else:
            size = (proba >= self.threshold).astype("float64")
        return size.rename("signal")

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        """Probability of the "up" class, indexed like ``X``."""
        if self._model is None or self._columns is None:
            raise RuntimeError("fit() must be called before predict_proba()")
        missing = set(self._columns) - set(X.columns)
        if missing:
            raise ValueError(f"X is missing columns seen during fit: {sorted(missing)}")

        proba = self._model.predict_proba(X[self._columns])
        classes = list(self._model.classes_)
        if 1 not in classes:
            # A fold with one class only — predict the constant it saw.
            return pd.Series(float(classes[0]), index=X.index)
        return pd.Series(proba[:, classes.index(1)], index=X.index)

    def feature_importances(self) -> pd.Series:
        """Impurity-based importances, descending.

        Treat these as a sanity check, not evidence: impurity importance is
        biased toward high-cardinality features. If one feature dominates
        completely, suspect leakage before celebrating.
        """
        if self._model is None or self._columns is None:
            raise RuntimeError("fit() must be called before feature_importances()")
        return pd.Series(
            self._model.feature_importances_, index=self._columns
        ).sort_values(ascending=False)

    def params(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "deadband_bps": self.deadband_bps,
            "threshold": self.threshold,
            "size_by_confidence": self.size_by_confidence,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
        }


@register("rf_leaky_demo")
class LeakyForestDemo(RandomForestDirection):
    """**Deliberately broken.** Reproduces the textbook result, for contrast.

    Trains the same forest against :func:`csl.labels.legacy_crossover_signal` —
    the contemporaneous crossover state — while the feature matrix contains
    ``sma_gap_10_60``, whose sign *is* that label. On five years of daily BTC it
    scores 99.5% out of sample and forecasts nothing — its Sharpe lands *below*
    buy-and-hold.

    It exists so the repo can show the failure rather than assert it: the
    benchmark table puts that 99.5% next to the P&L it actually buys, and
    :func:`csl.diagnostics.leakage_report` flags it automatically. The test suite
    asserts it stays broken, so nobody "fixes" the demonstration.

    Never use this as a template.
    """

    def build_labels(self, ohlcv: pd.DataFrame) -> LabelSet:
        from csl.labels import legacy_crossover_signal

        return legacy_crossover_signal(ohlcv["close"], short_window=10, long_window=60)

    def predict_signal(self, X: pd.DataFrame) -> pd.Series:
        # Plain 0/1, matching the original exercise rather than sizing by
        # confidence — the point is to reproduce it faithfully.
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype("float64").rename("signal")

    def params(self) -> dict[str, Any]:
        return {**super().params(), "WARNING": "leaky by design — baseline only"}
