"""Cross-validation splitters that respect the arrow of time.

``sklearn.model_selection.train_test_split(X, y, shuffle=True)`` is the single
most common way to get a wrong answer in financial ML, and it fails here twice
over:

* **Shuffling.** Bars are strongly autocorrelated and features are built from
  rolling windows up to 200 bars long. Neighbouring rows are near-duplicates,
  so a shuffled split puts almost-copies of every test row into training.
* **Label overlap.** A label with a 10-bar horizon at time ``t`` is determined
  by prices through ``t + 10``. Any training sample within 10 bars of the test
  set has already observed part of the test period.

The splitters here fix both. Both consume the ``t_end`` series produced by
:mod:`csl.labels`, which is what makes principled purging possible.

References
----------
Marcos López de Prado, *Advances in Financial Machine Learning* (2018), ch. 7.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

__all__ = ["PurgedWalkForward", "PurgedKFold", "purge_train_indices"]


def purge_train_indices(
    train_pos: np.ndarray,
    t_end: pd.Series,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    *,
    embargo_end: pd.Timestamp | None = None,
) -> np.ndarray:
    """Drop training samples whose label horizon reaches into the test window.

    Parameters
    ----------
    train_pos:
        Positional indices of candidate training samples.
    t_end:
        Per-sample time at which the label becomes known, indexed like the data
        and ordered to match positional indexing.
    test_start, test_end:
        Bounds of the test window, inclusive.
    embargo_end:
        If given, additionally drop training samples that *start* in
        ``(test_end, embargo_end]``. Only needed when training data can follow
        the test window, i.e. for K-fold rather than walk-forward.

    Returns
    -------
    The surviving subset of ``train_pos``, order preserved.
    """
    if train_pos.size == 0:
        return train_pos

    starts = t_end.index.to_numpy()[train_pos]
    ends = t_end.to_numpy()[train_pos]

    # A sample overlaps the test window when its [start, t_end] interval
    # intersects [test_start, test_end].
    overlaps = (ends >= np.datetime64(test_start)) & (starts <= np.datetime64(test_end))
    keep = ~overlaps

    if embargo_end is not None:
        in_embargo = (starts > np.datetime64(test_end)) & (
            starts <= np.datetime64(embargo_end)
        )
        keep &= ~in_embargo

    return train_pos[keep]


class _PurgedSplitter:
    """Shared plumbing: resolve ``t_end`` and validate inputs."""

    def __init__(self, n_splits: int, t_end: pd.Series | None = None) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        self.n_splits = n_splits
        self.t_end = t_end

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: ARG002
        """Number of splits. Present for scikit-learn compatibility."""
        return self.n_splits

    def _resolve(self, X, groups) -> pd.Series:
        """Pick up ``t_end`` from the constructor or from ``groups``.

        scikit-learn's ``split(X, y, groups)`` signature has no slot for label
        end times, so ``groups`` doubles as that channel. This keeps the
        splitters usable inside ``cross_validate`` and ``GridSearchCV``.
        """
        t_end = self.t_end if self.t_end is not None else groups
        if t_end is None:
            raise ValueError(
                "t_end is required — pass it to the constructor or as `groups`. "
                "Without label end times, purging is impossible and the split "
                "would leak. Use LabelSet.t_end."
            )
        if not isinstance(t_end, pd.Series):
            raise TypeError(f"t_end must be a pandas Series, got {type(t_end).__name__}")
        if len(t_end) != _n_samples(X):
            raise ValueError(
                f"t_end has {len(t_end)} rows but X has {_n_samples(X)}; "
                "align them with LabelSet.align(features) first"
            )
        if not isinstance(t_end.index, pd.DatetimeIndex):
            raise TypeError("t_end must be indexed by a DatetimeIndex")
        if not t_end.index.is_monotonic_increasing:
            raise ValueError("t_end index must be sorted ascending")
        return t_end


class PurgedWalkForward(_PurgedSplitter):
    """Expanding- or rolling-window walk-forward validation with purging.

    Each fold trains only on data strictly before its test window, which is how
    the model would actually be deployed. Folds run chronologically, so fold 0
    is the earliest test period.

    Parameters
    ----------
    n_splits:
        Number of sequential test windows.
    test_size:
        Bars per test window. Defaults to ``n // (n_splits + 1)``, which leaves
        the first block of that size as the initial training set.
    train_size:
        Bars per training window. ``None`` (default) means expanding — every
        fold trains on all available history. An integer gives a rolling window,
        which is the right choice when you believe old regimes are actively
        misleading rather than merely uninformative.
    gap:
        Extra bars to skip between train and test, on top of purging. Purging
        already removes label overlap; a gap additionally covers feature warm-up
        overlap if you want belt and braces.

    Examples
    --------
    >>> X, y, t_end = labelset.align(features)
    >>> cv = PurgedWalkForward(n_splits=5, t_end=t_end)
    >>> for train, test in cv.split(X):
    ...     model.fit(X.iloc[train], y.iloc[train])
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        test_size: int | None = None,
        train_size: int | None = None,
        gap: int = 0,
        t_end: pd.Series | None = None,
    ) -> None:
        super().__init__(n_splits, t_end)
        if test_size is not None and test_size < 1:
            raise ValueError(f"test_size must be >= 1, got {test_size}")
        if train_size is not None and train_size < 1:
            raise ValueError(f"train_size must be >= 1, got {train_size}")
        if gap < 0:
            raise ValueError(f"gap must be >= 0, got {gap}")
        self.test_size = test_size
        self.train_size = train_size
        self.gap = gap

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:  # noqa: ARG002
        t_end = self._resolve(X, groups)
        n = len(t_end)
        index = t_end.index

        test_size = self.test_size or n // (self.n_splits + 1)
        if test_size < 1:
            raise ValueError(
                f"{n} samples is too few for {self.n_splits} splits; "
                "reduce n_splits or set test_size explicitly"
            )

        for i in range(self.n_splits):
            test_start = n - (self.n_splits - i) * test_size
            test_stop = test_start + test_size
            if test_start <= 0:
                raise ValueError(
                    f"fold {i} has no training data: {n} samples cannot support "
                    f"{self.n_splits} folds of {test_size} bars. Reduce n_splits "
                    "or test_size."
                )

            test_pos = np.arange(test_start, min(test_stop, n))
            train_stop = max(test_start - self.gap, 0)
            train_start = 0 if self.train_size is None else max(train_stop - self.train_size, 0)
            train_pos = np.arange(train_start, train_stop)

            train_pos = purge_train_indices(
                train_pos,
                t_end,
                test_start=index[test_pos[0]],
                test_end=index[test_pos[-1]],
            )
            if train_pos.size == 0:
                raise ValueError(
                    f"fold {i} lost every training sample to purging. The label "
                    "horizon is long relative to test_size — shorten the horizon "
                    "or widen the folds."
                )
            yield train_pos, test_pos


class PurgedKFold(_PurgedSplitter):
    """K-fold over contiguous time blocks, with purging *and* an embargo.

    Unlike walk-forward, a fold's training set here includes data from *after*
    the test window. That is defensible when you are measuring a model's
    intrinsic skill rather than simulating deployment — but it needs an embargo
    as well as purging, because serial correlation leaks backwards too: the bars
    immediately after a test window are near-copies of its last bars.

    Parameters
    ----------
    embargo_pct:
        Fraction of the total sample embargoed after each test window. López de
        Prado suggests ~1%. Set 0 to disable.

    Notes
    -----
    Prefer :class:`PurgedWalkForward` for anything you intend to trade. Use this
    when you need every bar to appear in a test fold exactly once.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        embargo_pct: float = 0.01,
        t_end: pd.Series | None = None,
    ) -> None:
        super().__init__(n_splits, t_end)
        if not 0.0 <= embargo_pct < 1.0:
            raise ValueError(f"embargo_pct must be in [0, 1), got {embargo_pct}")
        self.embargo_pct = embargo_pct

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:  # noqa: ARG002
        t_end = self._resolve(X, groups)
        n = len(t_end)
        index = t_end.index
        embargo_bars = int(n * self.embargo_pct)

        bounds = [(b[0], b[-1] + 1) for b in np.array_split(np.arange(n), self.n_splits)]
        for start, stop in bounds:
            test_pos = np.arange(start, stop)
            train_pos = np.setdiff1d(np.arange(n), test_pos, assume_unique=True)

            embargo_stop = min(stop - 1 + embargo_bars, n - 1)
            train_pos = purge_train_indices(
                train_pos,
                t_end,
                test_start=index[start],
                test_end=index[stop - 1],
                embargo_end=index[embargo_stop] if embargo_bars else None,
            )
            if train_pos.size == 0:
                raise ValueError(
                    "a fold lost every training sample to purging and embargo; "
                    "reduce n_splits, embargo_pct, or the label horizon"
                )
            yield train_pos, test_pos


def _n_samples(X) -> int:
    if X is None:
        raise ValueError("X is required to determine the sample count")
    if isinstance(X, pd.DataFrame | pd.Series):
        return len(X.index)
    if isinstance(X, Sequence | np.ndarray):
        return len(X)
    return len(X)
