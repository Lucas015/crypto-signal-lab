"""Hyperparameter search that does not leak.

Tuning is where leakage climbs back in after the obvious mistakes have been fixed, and
it does so quietly. The usual pattern is to run a grid search or a Bayesian search over
the whole training set, take the winning configuration, and then report a score computed
on data the search itself already examined. The search has effectively read the answers,
and the number that comes out is a description of how hard it looked rather than of how
well the model generalises.

The scale of the problem is easy to underestimate. A modest grid of 24 combinations
evaluated over 1,000 samples gives the selection procedure 24 chances to find a
configuration that fits this particular sample's noise. Bayesian optimisation with a
couple of hundred evaluations, which is what the standard treatment of this exercise
uses, is a far more effective overfitting machine than any single model in the grid.

Two things in this module keep that under control.

**Inner scoring is purged and ordered.** Every candidate is scored by
:class:`csl.cv.PurgedWalkForward` over the training slice, so a candidate can never be
rewarded for having seen the future within its own evaluation.

**The search only ever sees training data.** :func:`csl.evaluate.walk_forward` runs the
search inside each outer fold and reports only outer-fold performance, which is nested
cross-validation. The outer fold stays untouched by selection, so its score means what
it appears to mean.

The searches themselves:

:class:`GridSearch`
    Exhaustive, and the right choice when the space is small and discrete. This is what
    ``GridSearchCV`` does, minus the shuffling.

:class:`BayesSearch`
    Gaussian-process surrogate with expected-improvement acquisition, which is the
    method described in Snoek et al. (2012). Implemented here on scikit-learn's
    ``GaussianProcessRegressor`` rather than pulled in as a dependency, because the
    machinery is short enough to read and the point of this module is to show what the
    optimiser is doing.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from csl.cv import PurgedWalkForward

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters to type checkers
    from csl.strategies.base import Strategy

__all__ = [
    "BayesSearch",
    "GridSearch",
    "SearchResult",
    "Trial",
    "score_candidate",
]

#: Default inner folds. Three is a compromise: the training slice of an outer fold is
#: already short, and every inner fold spent on scoring is data the candidate cannot be
#: fitted on.
DEFAULT_INNER_SPLITS = 3

#: Default objective. Balanced accuracy rather than plain accuracy, because a target
#: with a 55/45 class split rewards a constant prediction with 55% and plain accuracy
#: cannot tell that apart from a real edge.
DEFAULT_SCORING = "balanced_accuracy"


def _score(y_true: pd.Series, signal: pd.Series, scoring: str) -> float:
    """Score a strategy's own output, higher being better.

    Deliberately not a scikit-learn scorer. Those take an estimator and call
    ``predict`` on it, which would score the underlying classifier's raw decision and
    make the strategy's ``threshold`` and position sizing invisible to the search. A
    parameter the objective cannot see is a parameter the search will conclude does not
    matter, so the objective is computed from the signal the strategy actually emits.

    Losses are negated, following scikit-learn's convention, so every objective here is
    maximised.
    """
    y_pred = (signal > 0).astype("int8")
    zero = {"zero_division": 0}

    match scoring:
        case "accuracy":
            return float(accuracy_score(y_true, y_pred))
        case "balanced_accuracy":
            return float(balanced_accuracy_score(y_true, y_pred))
        case "f1":
            return float(f1_score(y_true, y_pred, **zero))
        case "precision":
            return float(precision_score(y_true, y_pred, **zero))
        case "recall":
            return float(recall_score(y_true, y_pred, **zero))
        case "roc_auc":
            if y_true.nunique() < 2:
                return float("nan")
            return float(roc_auc_score(y_true, signal))
        case "neg_log_loss":
            if y_true.nunique() < 2:
                return float("nan")
            return -float(log_loss(y_true, signal.clip(1e-6, 1 - 1e-6), labels=[0, 1]))
        case _:
            raise ValueError(
                f"unknown scoring {scoring!r}; available: accuracy, balanced_accuracy, "
                "f1, precision, recall, roc_auc, neg_log_loss"
            )


@dataclass(frozen=True)
class Trial:
    """One evaluated configuration."""

    params: dict[str, Any]
    score: float

    def __str__(self) -> str:
        rendered = ", ".join(f"{k}={v!r}" for k, v in sorted(self.params.items()))
        return f"{self.score:.4f}  {rendered}"


@dataclass
class SearchResult:
    """What a search found, and everything it looked at on the way."""

    best_params: dict[str, Any]
    best_score: float
    trials: list[Trial] = field(default_factory=list)
    method: str = ""

    @property
    def n_evaluations(self) -> int:
        return len(self.trials)

    def frame(self) -> pd.DataFrame:
        """Every trial as a DataFrame, best first.

        Worth looking at rather than skipping to ``best_params``: if the top twenty
        configurations are separated by less than the spread between inner folds, the
        search has been ranking noise and the winner is arbitrary.
        """
        if not self.trials:
            return pd.DataFrame(columns=["score"])
        rows = [{**t.params, "score": t.score} for t in self.trials]
        return pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True)

    @property
    def score_spread(self) -> float:
        """Best score minus worst. Small values mean the search found nothing."""
        if not self.trials:
            return float("nan")
        scores = [t.score for t in self.trials]
        return max(scores) - min(scores)

    def __str__(self) -> str:
        return (
            f"{self.method}: best {self.best_score:.4f} over {self.n_evaluations} "
            f"evaluations (spread {self.score_spread:.4f})\n  {self.best_params}"
        )


def score_candidate(
    strategy: Strategy,
    params: Mapping[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    t_end: pd.Series,
    *,
    n_splits: int = DEFAULT_INNER_SPLITS,
    scoring: str = DEFAULT_SCORING,
) -> float:
    """Score one configuration by purged walk-forward over the given slice.

    The strategy is reconfigured and refitted from scratch on every inner fold, so no
    state survives between candidates or between folds.

    Returns the mean inner-fold score, or ``nan`` if the slice is too short to split at
    all, which lets a caller drop the candidate rather than crash the search.
    """
    candidate = strategy.set_params(**params)

    try:
        cv = PurgedWalkForward(n_splits=n_splits, t_end=t_end)
        folds = list(cv.split(X))
    except ValueError:
        # Slice too short for this many folds. The caller decides what to do.
        return float("nan")

    scores: list[float] = []
    for train_idx, test_idx in folds:
        y_train = y.iloc[train_idx]
        if y_train.nunique() < 2:
            continue  # a single-class training fold teaches nothing
        candidate.fit(X.iloc[train_idx], y_train)
        signal = candidate.predict_signal(X.iloc[test_idx])
        score = _score(y.iloc[test_idx], signal, scoring)
        if np.isfinite(score):
            scores.append(score)

    return float(np.mean(scores)) if scores else float("nan")


class GridSearch:
    """Exhaustive search over a discrete grid, scored by purged walk-forward.

    Parameters
    ----------
    grid:
        Mapping of parameter name to the values to try. The Cartesian product is
        evaluated, so the cost is the product of the list lengths.
    n_splits:
        Inner folds per candidate.
    scoring:
        Any scikit-learn scorer name.

    Notes
    -----
    Nothing here is shuffled and nothing is scored on data outside the slice it is
    given. Those two properties are the entire difference from ``GridSearchCV`` on this
    kind of data.
    """

    def __init__(
        self,
        grid: Mapping[str, Sequence[Any]],
        *,
        n_splits: int = DEFAULT_INNER_SPLITS,
        scoring: str = DEFAULT_SCORING,
    ) -> None:
        if not grid:
            raise ValueError("grid is empty; nothing to search")
        for name, values in grid.items():
            if not isinstance(values, Iterable) or isinstance(values, str):
                raise TypeError(f"grid[{name!r}] must be a sequence of values")
            if len(list(values)) == 0:
                raise ValueError(f"grid[{name!r}] is empty")
        self.grid = {k: list(v) for k, v in grid.items()}
        self.n_splits = n_splits
        self.scoring = scoring

    @property
    def size(self) -> int:
        """Number of configurations this search will evaluate."""
        total = 1
        for values in self.grid.values():
            total *= len(values)
        return total

    def search(
        self, strategy: Strategy, X: pd.DataFrame, y: pd.Series, t_end: pd.Series
    ) -> SearchResult:
        names = list(self.grid)
        trials: list[Trial] = []

        for combination in product(*(self.grid[n] for n in names)):
            params = dict(zip(names, combination, strict=True))
            score = score_candidate(
                strategy, params, X, y, t_end, n_splits=self.n_splits, scoring=self.scoring
            )
            if np.isfinite(score):
                trials.append(Trial(params=params, score=score))

        return _best(trials, method=f"grid[{self.size}]")


class BayesSearch:
    """Gaussian-process search with expected-improvement acquisition.

    A surrogate model of the objective is fitted to the configurations evaluated so far,
    and the next configuration is the one maximising expected improvement over the best
    score seen. Compared with a grid of the same budget it spends far fewer evaluations
    on regions the surrogate already believes are poor, which is the whole argument for
    it.

    Parameters
    ----------
    bounds:
        Mapping of parameter name to ``(low, high)``. **A pair of ints is treated as an
        integer parameter** and rounded before use, so ``(2, 8)`` searches depths and
        ``(0.2, 1.0)`` searches a fraction. This is worth knowing because
        ``(2, 8)`` and ``(2.0, 8.0)`` behave differently on purpose.
    n_init:
        Random configurations evaluated before the surrogate is trusted. With too few,
        the first fitted GP is confidently wrong and the search wastes its budget
        recovering.
    n_iter:
        Surrogate-guided evaluations after the initial sample.
    xi:
        Exploration term in expected improvement. Larger values wander further from the
        current best.
    n_candidates:
        Random points scored by the acquisition function each iteration. Maximising
        acquisition by sampling is cruder than a gradient method but has no failure
        mode, which matters more here than the last decimal place.
    random_state:
        Seeded, so a fold's chosen parameters are reproducible.

    Notes
    -----
    The total evaluation count is ``n_init + n_iter``, and the defaults are deliberately
    modest. The standard treatment of this exercise uses 20 initial points plus 200
    iterations over roughly a thousand samples, which is enough selection pressure to
    fit the sample's noise thoroughly. Nesting the search means an inflated inner score
    no longer contaminates the reported result, but it does not make a 220-evaluation
    search on 1,000 samples a good idea.
    """

    def __init__(
        self,
        bounds: Mapping[str, tuple[float, float]],
        *,
        n_init: int = 8,
        n_iter: int = 16,
        xi: float = 0.01,
        n_candidates: int = 512,
        n_splits: int = DEFAULT_INNER_SPLITS,
        scoring: str = DEFAULT_SCORING,
        random_state: int = 42,
    ) -> None:
        if not bounds:
            raise ValueError("bounds is empty; nothing to search")
        for name, pair in bounds.items():
            low, high = pair
            if not low < high:
                raise ValueError(f"bounds[{name!r}] must be (low, high) with low < high")
        if n_init < 2:
            raise ValueError(f"n_init must be >= 2, got {n_init}")
        if n_iter < 0:
            raise ValueError(f"n_iter must be >= 0, got {n_iter}")

        self.bounds = {k: (v[0], v[1]) for k, v in bounds.items()}
        # A pair of Python ints means an integer parameter.
        self.integer_params = {
            k for k, v in bounds.items() if isinstance(v[0], int) and isinstance(v[1], int)
        }
        self.n_init = n_init
        self.n_iter = n_iter
        self.xi = xi
        self.n_candidates = n_candidates
        self.n_splits = n_splits
        self.scoring = scoring
        self.random_state = random_state

    @property
    def size(self) -> int:
        return self.n_init + self.n_iter

    # -- coordinate transforms -------------------------------------------

    def _to_params(self, unit: np.ndarray) -> dict[str, Any]:
        """Map a point in the unit hypercube to real parameter values.

        The GP works in ``[0, 1]`` per dimension so that a depth searched over ``(2, 8)``
        and a fraction searched over ``(0.2, 1.0)`` get comparable length scales. Without
        that, the kernel's single length scale is dominated by whichever parameter
        happens to have the widest raw range.
        """
        params: dict[str, Any] = {}
        for value, (name, (low, high)) in zip(unit, self.bounds.items(), strict=True):
            raw = low + value * (high - low)
            params[name] = int(round(raw)) if name in self.integer_params else float(raw)
        return params

    # -- the search ------------------------------------------------------

    def search(
        self, strategy: Strategy, X: pd.DataFrame, y: pd.Series, t_end: pd.Series
    ) -> SearchResult:
        rng = np.random.default_rng(self.random_state)
        dims = len(self.bounds)

        observed_x: list[np.ndarray] = []
        observed_y: list[float] = []
        trials: list[Trial] = []

        def evaluate(unit: np.ndarray) -> None:
            params = self._to_params(unit)
            score = score_candidate(
                strategy, params, X, y, t_end, n_splits=self.n_splits, scoring=self.scoring
            )
            if not np.isfinite(score):
                return
            observed_x.append(unit)
            observed_y.append(score)
            trials.append(Trial(params=params, score=score))

        # Phase 1: random sample, to give the surrogate something to fit.
        for unit in rng.random((self.n_init, dims)):
            evaluate(unit)

        if not observed_x:
            raise ValueError(
                "no candidate could be scored; the training slice is too short for "
                f"{self.n_splits} inner folds"
            )

        # Phase 2: surrogate-guided. Matern(nu=2.5) rather than a squared exponential
        # because it assumes less smoothness, and a cross-validation objective is a
        # noisy, not-especially-smooth function of its hyperparameters. WhiteKernel
        # models that noise explicitly instead of forcing the GP to interpolate it.
        # Bounds are wide on purpose. A cross-validation objective over a handful of
        # points often wants a length scale or a noise level right at the edge of a
        # tighter range, and scikit-learn warns every time the optimiser lands there.
        kernel = ConstantKernel(1.0, (1e-4, 1e4)) * Matern(
            length_scale=np.full(dims, 0.3), length_scale_bounds=(1e-3, 1e4), nu=2.5
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-10, 1e1))

        for _ in range(self.n_iter):
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=2,
                random_state=self.random_state,
            )
            # Fitting a GP to a handful of noisy points routinely puts a
            # hyperparameter on the edge of its range, and scikit-learn suggests
            # widening bounds that are already very wide. The advice does not apply
            # when the real problem is having six observations, and the warning would
            # fire on every iteration of every search.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(np.asarray(observed_x), np.asarray(observed_y))

            candidates = rng.random((self.n_candidates, dims))
            improvement = _expected_improvement(gp, candidates, max(observed_y), self.xi)
            evaluate(candidates[int(np.argmax(improvement))])

        return _best(trials, method=f"bayes[{self.size}]")


def _expected_improvement(
    gp: GaussianProcessRegressor, candidates: np.ndarray, best: float, xi: float
) -> np.ndarray:
    """Expected improvement over ``best``, for maximisation.

    ``EI = (mu - best - xi) * Phi(z) + sigma * phi(z)``, where ``z`` is that gap in
    units of the surrogate's own uncertainty. The first term rewards a candidate the
    surrogate simply expects to be better; the second rewards one it is unsure about.
    Balancing those two is what stops the search collapsing onto the current best point.
    """
    from scipy.stats import norm

    mu, sigma = gp.predict(candidates, return_std=True)
    sigma = np.maximum(sigma, 1e-12)  # a zero-variance point has no expected improvement
    gap = mu - best - xi
    z = gap / sigma
    ei = gap * norm.cdf(z) + sigma * norm.pdf(z)
    return np.maximum(ei, 0.0)


def _best(trials: list[Trial], *, method: str) -> SearchResult:
    if not trials:
        raise ValueError(
            "every candidate failed to score; the slice is probably too short for the "
            "requested number of inner folds"
        )
    winner = max(trials, key=lambda t: t.score)
    return SearchResult(
        best_params=dict(winner.params),
        best_score=winner.score,
        trials=trials,
        method=method,
    )


#: Anything with a ``search`` method of this shape can be passed to `walk_forward`.
Search = Callable[..., SearchResult]
