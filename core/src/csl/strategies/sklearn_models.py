"""The model families a spot-check survey should cover.

The standard treatment of this exercise compares nine estimator families before
settling on a random forest, and that comparison is worth keeping, because "we chose a
random forest" is an assertion until something has been measured against it. All of them
predict the same forward-looking target through the same harness, so the table they
produce is a genuine comparison rather than nine differently-configured experiments.

Two things differ from the usual spot-check.

**Scaling happens inside the fold.** k-nearest neighbours, logistic regression and the
multi-layer perceptron all need standardised inputs, and the conventional approach is to
call ``StandardScaler().fit_transform(X)`` once before splitting. That fits the scaler on
data the model is later scored against, which leaks the test set's mean and variance into
training. Wrapping the scaler and the estimator in a ``Pipeline`` fixes it completely,
because ``Pipeline.fit`` only ever sees the training fold.

**Every family declares its own search space.** :meth:`tuning_grid` and
:meth:`tuning_bounds` are what :mod:`csl.tuning` searches, and keeping them next to the
estimator means the space and the model cannot drift apart.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from csl.features import build_features
from csl.labels import LabelSet, forward_direction
from csl.strategies.base import Strategy, register

__all__ = [
    "AdaBoostDirection",
    "DecisionTreeDirection",
    "GradientBoostingDirection",
    "KNeighboursDirection",
    "LinearDiscriminantDirection",
    "LogisticDirection",
    "NaiveBayesDirection",
    "NeuralNetDirection",
    "SklearnDirection",
]


class SklearnDirection(Strategy):
    """Shared machinery: forward-direction target, one scikit-learn estimator.

    Subclasses supply :meth:`build_estimator`, the extra entries for :meth:`params`, and
    their search spaces. Everything else, including the deadband, the confidence sizing
    and the in-fold scaling, is handled here so that every family is treated identically.

    Parameters
    ----------
    horizon:
        Bars ahead the label looks.
    deadband_bps:
        Training bars whose forward move is smaller than this are dropped, because a
        correct call on a move smaller than one round trip still loses money.
    threshold:
        Minimum predicted probability of "up" required to hold a position.
    size_by_confidence:
        Scale the position linearly from 0 at ``threshold`` to 1 at certainty, rather
        than switching between flat and fully long.
    """

    #: Standardise inputs inside the fold. Distance and gradient based models need it;
    #: trees are invariant to monotone transforms of individual features and do not.
    needs_scaling: bool = False

    def __init__(
        self,
        *,
        horizon: int = 5,
        deadband_bps: float = 20.0,
        threshold: float = 0.55,
        size_by_confidence: bool = True,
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
        self.random_state = random_state
        self.interval = interval
        self._model: BaseEstimator | None = None
        self._columns: list[str] | None = None

    # -- to be supplied by subclasses -------------------------------------

    @abstractmethod
    def build_estimator(self) -> BaseEstimator:
        """A fresh, unfitted estimator configured from the current parameters."""

    def model_params(self) -> dict[str, Any]:
        """The subclass's own hyperparameters, merged into :meth:`params`."""
        return {}

    # -- Strategy interface ------------------------------------------------

    def build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        return build_features(ohlcv, interval=self.interval)

    def build_labels(self, ohlcv: pd.DataFrame) -> LabelSet:
        return forward_direction(
            ohlcv["close"], horizon=self.horizon, deadband_bps=self.deadband_bps
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SklearnDirection:
        estimator = self.build_estimator()
        # Pipeline rather than a pre-scaled matrix: the scaler is fitted on this fold's
        # training rows only, so the test fold's mean and variance stay unknown to it.
        self._model = (
            Pipeline([("scale", StandardScaler()), ("model", estimator)])
            if self.needs_scaling
            else estimator
        )
        self._columns = list(X.columns)
        self._model.fit(X, y)
        return self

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
            # A training fold with one class only; predict the constant it saw.
            return pd.Series(float(classes[0]), index=X.index)
        return pd.Series(proba[:, classes.index(1)], index=X.index)

    def predict_signal(self, X: pd.DataFrame) -> pd.Series:
        proba = self.predict_proba(X)
        if self.size_by_confidence:
            span = 1.0 - self.threshold
            size = ((proba - self.threshold) / span).clip(lower=0.0, upper=1.0)
        else:
            size = (proba >= self.threshold).astype("float64")
        return size.rename("signal")

    def feature_importances(self) -> pd.Series:
        """Per-feature influence, descending, however this family expresses it.

        Tree ensembles report impurity reduction, linear models the magnitude of their
        coefficients. Neither is evidence on its own, and impurity importance in
        particular is biased toward high-cardinality features, so a single feature
        dominating completely should prompt a leakage check rather than a celebration.
        """
        if self._model is None or self._columns is None:
            raise RuntimeError("fit() must be called before feature_importances()")

        final = self._model[-1] if isinstance(self._model, Pipeline) else self._model
        if hasattr(final, "feature_importances_"):
            values = np.asarray(final.feature_importances_, dtype="float64")
        elif hasattr(final, "coef_"):
            values = np.abs(np.asarray(final.coef_, dtype="float64")).ravel()
        else:
            raise AttributeError(
                f"{type(final).__name__} exposes neither feature_importances_ nor coef_, "
                "so it has no per-feature attribution to report"
            )
        return pd.Series(values, index=self._columns).sort_values(ascending=False)

    def params(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "deadband_bps": self.deadband_bps,
            "threshold": self.threshold,
            "size_by_confidence": self.size_by_confidence,
            **self.model_params(),
        }

    def _reset_fitted_state(self) -> None:
        self._model = None
        self._columns = None


# --------------------------------------------------------------------------
# The families
# --------------------------------------------------------------------------


@register("logistic")
class LogisticDirection(SklearnDirection):
    """Regularised logistic regression. The linear baseline worth beating."""

    needs_scaling = True

    def __init__(self, *, C: float = 1.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.C = C

    def build_estimator(self) -> BaseEstimator:
        return LogisticRegression(
            C=self.C, max_iter=2000, class_weight="balanced", random_state=self.random_state
        )

    def model_params(self) -> dict[str, Any]:
        return {"C": self.C}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"C": [0.01, 0.1, 1.0, 10.0], "threshold": [0.52, 0.55, 0.60]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"C": (0.001, 100.0), "threshold": (0.51, 0.70)}


@register("lda")
class LinearDiscriminantDirection(SklearnDirection):
    """Linear discriminant analysis with shrinkage.

    Shrinkage matters on 22 correlated technical features, where the unregularised
    covariance estimate is close to singular.
    """

    needs_scaling = True

    def __init__(self, *, shrinkage: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.shrinkage = shrinkage

    def build_estimator(self) -> BaseEstimator:
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=self.shrinkage)

    def model_params(self) -> dict[str, Any]:
        return {"shrinkage": self.shrinkage}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"shrinkage": [0.0, 0.1, 0.3, 0.6, 0.9], "threshold": [0.52, 0.55]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"shrinkage": (0.0, 0.99), "threshold": (0.51, 0.70)}


@register("knn")
class KNeighboursDirection(SklearnDirection):
    """k-nearest neighbours.

    Instructive on this problem for the wrong reasons: with autocorrelated features, a
    neighbour in feature space is very often a neighbour in time, so this family is the
    one most flattered by a shuffled split and the one most punished by an honest one.
    """

    needs_scaling = True

    def __init__(self, *, n_neighbors: int = 25, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_neighbors = n_neighbors

    def build_estimator(self) -> BaseEstimator:
        return KNeighborsClassifier(n_neighbors=self.n_neighbors, weights="distance")

    def model_params(self) -> dict[str, Any]:
        return {"n_neighbors": self.n_neighbors}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"n_neighbors": [5, 15, 25, 50, 100], "threshold": [0.52, 0.55]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"n_neighbors": (3, 150), "threshold": (0.51, 0.70)}


@register("cart")
class DecisionTreeDirection(SklearnDirection):
    """A single decision tree. Included because it shows what the ensembles are fixing."""

    def __init__(self, *, max_depth: int = 4, min_samples_leaf: int = 30, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def build_estimator(self) -> BaseEstimator:
        return DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced",
            random_state=self.random_state,
        )

    def model_params(self) -> dict[str, Any]:
        return {"max_depth": self.max_depth, "min_samples_leaf": self.min_samples_leaf}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [10, 30, 60]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"max_depth": (2, 10), "min_samples_leaf": (5, 100)}


@register("naive_bayes")
class NaiveBayesDirection(SklearnDirection):
    """Gaussian naive Bayes.

    Its independence assumption is badly violated here, since several of these features
    are near-duplicates of each other by construction. That is the point of including it.
    """

    def __init__(self, *, var_smoothing: float = 1e-9, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.var_smoothing = var_smoothing

    def build_estimator(self) -> BaseEstimator:
        return GaussianNB(var_smoothing=self.var_smoothing)

    def model_params(self) -> dict[str, Any]:
        return {"var_smoothing": self.var_smoothing}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5], "threshold": [0.52, 0.55]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"threshold": (0.51, 0.70)}


@register("mlp")
class NeuralNetDirection(SklearnDirection):
    """A small multi-layer perceptron.

    Deliberately small. On roughly 1,500 daily bars, capacity is not the binding
    constraint and a wide network simply memorises the training fold faster.

    **Solved with lbfgs, and the reason is a cautionary tale.** This started on `adam`
    with `max_iter=1500`, which emitted a ConvergenceWarning on every fold: the optimiser
    was stopping because it ran out of iterations, not because it had found a minimum.
    Left that way, this strategy reported the best Sharpe in the whole survey at 0.81 and
    the best accuracy at 55.2%. Allowing it to converge, by switching to the solver
    scikit-learn recommends for small datasets, takes it to a Sharpe of -0.05 and a log
    loss of 4.97 against the 0.693 of an uninformative forecast.

    So the strongest apparent result in the comparison was an artifact of a half-fitted
    model. Worth noticing that log loss had already flagged it, at 1.39 while its accuracy
    looked fine, which is the argument for watching a proper scoring rule rather than
    accuracy alone.

    The iteration budget is measured, not guessed. See `build_estimator`.
    """

    needs_scaling = True

    def __init__(
        self, *, hidden_units: int = 16, alpha: float = 1e-3, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.hidden_units = hidden_units
        self.alpha = alpha

    def build_estimator(self) -> BaseEstimator:
        return MLPClassifier(
            hidden_layer_sizes=(int(self.hidden_units),),
            alpha=self.alpha,
            # lbfgs rather than adam: converges on a sample this small, where adam does
            # not within any reasonable iteration budget. See the class docstring for what
            # a non-converged fit did to the reported numbers.
            solver="lbfgs",
            # Generous, and measured rather than guessed. Across five walk-forward folds
            # lbfgs needs 176, 453, 875, 6960 and 3909 iterations: the later folds train
            # on more history and take far longer to settle. A cap of 1500 silently
            # truncated the last two, which is exactly how this strategy came to report
            # the best Sharpe in the survey on a half-fitted model.
            max_iter=10_000,
            random_state=self.random_state,
        )

    def model_params(self) -> dict[str, Any]:
        return {"hidden_units": self.hidden_units, "alpha": self.alpha}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"hidden_units": [8, 16, 32], "alpha": [1e-4, 1e-3, 1e-2]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"hidden_units": (4, 64), "alpha": (1e-5, 1e-1)}


@register("adaboost")
class AdaBoostDirection(SklearnDirection):
    """AdaBoost over shallow trees."""

    def __init__(
        self, *, n_estimators: int = 200, learning_rate: float = 0.5, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def build_estimator(self) -> BaseEstimator:
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=int(self.n_estimators),
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )

    def model_params(self) -> dict[str, Any]:
        return {"n_estimators": self.n_estimators, "learning_rate": self.learning_rate}

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"n_estimators": [100, 200], "learning_rate": [0.1, 0.5, 1.0]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {"n_estimators": (50, 400), "learning_rate": (0.01, 1.5)}


@register("gbm")
class GradientBoostingDirection(SklearnDirection):
    """Gradient boosting."""

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def build_estimator(self) -> BaseEstimator:
        return GradientBoostingClassifier(
            n_estimators=int(self.n_estimators),
            learning_rate=self.learning_rate,
            max_depth=int(self.max_depth),
            subsample=0.8,
            random_state=self.random_state,
        )

    def model_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
        }

    def tuning_grid(self) -> dict[str, list[Any]]:
        return {"learning_rate": [0.01, 0.05, 0.2], "max_depth": [2, 3, 5]}

    def tuning_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "learning_rate": (0.005, 0.3),
            "max_depth": (2, 6),
            "n_estimators": (50, 400),
        }
