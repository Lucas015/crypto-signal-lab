"""Random forest on a forward-looking direction label.

The honest version of the exercise. Same model family as the original, same feature
vocabulary, with four differences that account for most of the change in the result:

* the target is the *future* return's sign rather than the present crossover state,
* small moves inside a configurable deadband are dropped rather than forced into a
  class, since they are unprofitable after costs and only add label noise,
* the position is sized from predicted probability, so a 0.51 forecast does not produce
  the same bet as a 0.95 one,
* nothing is fitted outside a fold, scalers included.

Expect out-of-sample accuracy in the low fifties. That is what this problem actually
offers, and a number in the nineties means the label leaked.

`LeakyForestDemo` at the bottom of this module is the counterexample, kept deliberately
broken so the repository can show the failure rather than assert it.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier

from csl.labels import LabelSet
from csl.strategies.base import register
from csl.strategies.sklearn_models import SklearnDirection

__all__ = ["LeakyForestDemo", "RandomForestDirection"]


@register("rf_direction")
class RandomForestDirection(SklearnDirection):
    """Random forest predicting the sign of the forward return.

    Parameters
    ----------
    horizon:
        Bars ahead the label looks. Longer horizons are easier to predict and cheaper to
        trade, at the cost of holding risk for longer.
    deadband_bps:
        Training bars whose forward move is smaller than this are dropped. The default of
        20 bps is roughly one round trip at retail cost, and below that a correct call
        still loses money.
    threshold:
        Minimum predicted probability of "up" required to hold a position. Raising it
        trades less often and pays less in fees.
    size_by_confidence:
        Scale the position linearly from 0 at ``threshold`` to 1 at certainty rather than
        switching between flat and fully long, which reduces turnover and the cost drag
        that comes with it.
    n_estimators, max_depth, min_samples_leaf, max_features:
        Passed through to :class:`~sklearn.ensemble.RandomForestClassifier`. The defaults
        are deliberately conservative, because a deep forest on 1,500 noisy daily bars
        memorises its training fold and walk-forward evaluation will say so.

    Notes
    -----
    No feature scaling, and ``needs_scaling`` stays False. Trees are invariant to
    monotone transforms of individual features, so a scaler buys nothing here while
    remaining a standing leak risk if anyone later fits one outside a fold.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 300,
        max_depth: int | None = 4,
        min_samples_leaf: int = 20,
        max_features: str | float = "sqrt",
        class_weight: str | None = "balanced",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight

    def build_estimator(self) -> BaseEstimator:
        return RandomForestClassifier(
            n_estimators=int(self.n_estimators),
            max_depth=None if self.max_depth is None else int(self.max_depth),
            min_samples_leaf=int(self.min_samples_leaf),
            max_features=self.max_features,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=-1,
        )

    def model_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "class_weight": self.class_weight,
        }

    def tuning_grid(self) -> dict[str, list[Any]]:
        """The grid, kept close to the original's shape but with depth capped.

        The original searches ``n_estimators`` over 20 and 80 and ``max_depth`` over 5
        and 10. More trees in a random forest reduce variance and cannot overfit, so
        searching that axis mostly buys compute; depth is where the interesting tradeoff
        lives, so the values here concentrate there.
        """
        return {
            "max_depth": [2, 3, 4, 6],
            "min_samples_leaf": [10, 20, 50],
            "max_features": ["sqrt", 0.5],
        }

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        """Continuous space for the Bayesian search.

        ``max_samples`` is absent on purpose: it only applies when ``bootstrap=True``
        and interacts with ``class_weight="balanced"`` in ways that make a search over it
        hard to interpret.
        """
        return {
            "max_depth": (2, 12),
            "min_samples_leaf": (5, 80),
            "n_estimators": (100, 500),
        }


@register("rf_leaky_demo")
class LeakyForestDemo(RandomForestDirection):
    """**Deliberately broken.** Reproduces the original result, for contrast.

    Trains the same forest against :func:`csl.labels.legacy_crossover_signal`, the
    contemporaneous crossover state, while the feature matrix contains ``sma_gap_10_60``,
    whose sign *is* that label. On five years of daily BTC it scores 99.5% out of sample
    and forecasts nothing, with a Sharpe that lands below buy-and-hold.

    It exists so the repository can show the failure rather than assert it. The benchmark
    table puts that 99.5% next to the P&L it actually buys, and
    :func:`csl.diagnostics.leakage_report` flags it automatically. The test suite asserts
    it stays broken, so nobody helpfully fixes the demonstration.

    Never use this as a template.
    """

    def build_labels(self, ohlcv: pd.DataFrame) -> LabelSet:
        from csl.labels import legacy_crossover_signal

        return legacy_crossover_signal(ohlcv["close"], short_window=10, long_window=60)

    def predict_signal(self, X: pd.DataFrame) -> pd.Series:
        # Plain 0/1 rather than sizing by confidence, matching the original.
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype("float64").rename("signal")

    def params(self) -> dict[str, Any]:
        return {**super().params(), "WARNING": "leaky by design, baseline only"}
