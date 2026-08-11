"""The strategy plugin interface.

A strategy owns four decisions and nothing else:

1. what features to compute from OHLCV,
2. what to predict (the label),
3. how to fit,
4. how to turn a fitted prediction into a target position.

Everything downstream — splitting, purging, backtesting, costs, reporting — is
handled by the harness and is identical for every strategy. That is what makes
the comparison table meaningful: two strategies differ only where they claim to
differ.

Adding one is the whole contribution path for this repo:

    from csl.strategies import Strategy, register

    @register("my_idea")
    class MyIdea(Strategy):
        def build_features(self, ohlcv): ...
        def build_labels(self, ohlcv): ...
        def fit(self, X, y): ...
        def predict_signal(self, X): ...

Subclasses must not look at data outside ``X`` in ``predict_signal``, and must
not use ``ohlcv`` rows after ``t`` when computing the features for ``t``. Both
rules are enforced for every registered strategy by the shared test suite.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from csl.labels import LabelSet

__all__ = ["Strategy", "RuleStrategy", "register", "get_strategy", "available_strategies"]

_REGISTRY: dict[str, type[Strategy]] = {}


def register(name: str):
    """Class decorator adding a strategy to the global registry."""

    def decorator(cls: type[Strategy]) -> type[Strategy]:
        if not issubclass(cls, Strategy):
            raise TypeError(f"{cls.__name__} must subclass Strategy")
        if name in _REGISTRY:
            raise ValueError(f"strategy {name!r} is already registered by {_REGISTRY[name]}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_strategy(name: str) -> type[Strategy]:
    """Look up a registered strategy class by name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown strategy {name!r}; registered: {sorted(_REGISTRY)}"
        ) from None


def available_strategies() -> dict[str, type[Strategy]]:
    """Copy of the registry, for the API's ``/strategies`` endpoint."""
    return dict(_REGISTRY)


class Strategy(ABC):
    """Base class for every signal generator."""

    #: Set by :func:`register`.
    name: str = "unnamed"

    #: Bar size this strategy expects, used for annualising and for the
    #: causality tests' warm-up allowance.
    interval: str = "1d"

    #: True when the strategy has learnable parameters. Rule-based strategies
    #: set False so the harness can skip fitting entirely.
    is_fittable: bool = True

    @abstractmethod
    def build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Return a causal, scale-free feature matrix indexed like ``ohlcv``."""

    @abstractmethod
    def build_labels(self, ohlcv: pd.DataFrame) -> LabelSet:
        """Return the supervised target, carrying its ``t_end``."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Strategy:
        """Fit on one training fold. Must be callable repeatedly — the harness
        refits from scratch for every fold, so any state from a previous call has
        to be discarded, not accumulated."""

    @abstractmethod
    def predict_signal(self, X: pd.DataFrame) -> pd.Series:
        """Target position per bar, indexed like ``X``.

        ``1`` = fully long, ``0`` = flat, ``-1`` = fully short. Fractions are
        allowed for sized positions. The harness applies the execution lag, so
        do *not* shift the output here — that would double-lag it.
        """

    def params(self) -> dict[str, Any]:
        """Hyperparameters, for logging and for the API to echo back."""
        return {}

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.params().items())
        return f"{type(self).__name__}({params})"


class RuleStrategy(Strategy):
    """A strategy with no learnable parameters.

    ``fit`` is a no-op, so the same walk-forward harness can evaluate rules and
    models side by side without special-casing either. This matters: the rule
    baseline has to be measured through exactly the same costs, lags and folds as
    the model it is being compared against, or the comparison is rigged.
    """

    is_fittable = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RuleStrategy:  # noqa: ARG002
        return self
