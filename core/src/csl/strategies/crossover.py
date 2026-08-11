"""The moving-average crossover — the baseline every model must beat.

This is the rule the textbook exercise accidentally trains a random forest to
reproduce. Stated plainly as a rule it takes four lines, needs no fitting, and
has no hyperparameter search. Any machine-learning strategy in this repo has to
beat it on cost-aware, risk-adjusted return through the identical harness, or it
is not an improvement — it is a more expensive way to compute an inequality.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from csl.features import sma
from csl.labels import LabelSet, forward_direction
from csl.strategies.base import RuleStrategy, register

__all__ = ["SmaCrossover"]


@register("sma_crossover")
class SmaCrossover(RuleStrategy):
    """Long while SMA(short) > SMA(long), flat otherwise.

    Parameters
    ----------
    short_window, long_window:
        The two averages. Defaults (10, 60) match the classic exercise.
    interval:
        Bar size, passed through to the harness for annualisation.

    Notes
    -----
    ``build_labels`` returns a genuine forward-direction label rather than the
    crossover state. The rule ignores labels when generating signals — ``fit`` is
    a no-op — but the harness still needs a target to report classification
    metrics against, and that target must be forward-looking for those metrics to
    mean anything.
    """

    def __init__(
        self,
        short_window: int = 10,
        long_window: int = 60,
        *,
        interval: str = "1d",
        label_horizon: int = 1,
    ) -> None:
        if short_window >= long_window:
            raise ValueError(
                f"short_window ({short_window}) must be < long_window ({long_window})"
            )
        self.short_window = short_window
        self.long_window = long_window
        self.interval = interval
        self.label_horizon = label_horizon

    def build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Only the signed, normalised gap between the two averages is needed.

        Dividing by the slow average makes the column dimensionless, so the same
        threshold applies in 2015 and in 2025.
        """
        close = ohlcv["close"].astype("float64")
        slow = sma(close, self.long_window)
        gap = (sma(close, self.short_window) - slow) / slow
        return pd.DataFrame({"sma_gap": gap}).dropna()

    def build_labels(self, ohlcv: pd.DataFrame) -> LabelSet:
        return forward_direction(ohlcv["close"], horizon=self.label_horizon)

    def predict_signal(self, X: pd.DataFrame) -> pd.Series:
        return (X["sma_gap"] > 0).astype("float64").rename("signal")

    def params(self) -> dict[str, Any]:
        return {
            "short_window": self.short_window,
            "long_window": self.long_window,
            "label_horizon": self.label_horizon,
        }
