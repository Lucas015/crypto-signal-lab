"""Walk-forward evaluation: the only sanctioned way to score a strategy here.

The output is a single out-of-sample signal series stitched from folds, each
predicted by a model that saw only prior data, then run through the cost-aware
backtester. That series is the honest answer to "what would this have done".

What this deliberately does *not* offer is a ``fit(X_train); score(X_test)``
convenience path on a random split. There is no correct way to use one on
overlapping time series, so it is absent rather than discouraged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from csl.backtest import BacktestResult, CostModel, run_backtest
from csl.cv import PurgedWalkForward
from csl.diagnostics import LeakageReport, leakage_report
from csl.strategies.base import Strategy
from csl.tuning import BayesSearch, GridSearch, SearchResult

__all__ = ["EvaluationResult", "walk_forward", "compare_strategies"]


@dataclass
class EvaluationResult:
    """Everything one walk-forward run produced."""

    strategy: str
    params: dict[str, Any]
    folds: pd.DataFrame
    oos_signal: pd.Series
    oos_label: pd.Series
    backtest: BacktestResult
    leakage: LeakageReport | None = None
    #: One entry per outer fold when a search was supplied, otherwise empty. Reading
    #: these matters: if the chosen parameters swing wildly from fold to fold, the search
    #: is ranking noise and its winner is arbitrary.
    searches: list[SearchResult] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tuned(self) -> bool:
        return bool(self.searches)

    def chosen_params(self) -> pd.DataFrame:
        """Per-fold winning configuration and its inner score.

        Empty when no search ran. Parameter stability across folds is the thing to look
        for, and a column that changes every fold is telling you that axis does not
        matter as much as the search implied.
        """
        if not self.searches:
            return pd.DataFrame()
        rows = [
            {"fold": i, **s.best_params, "inner_score": s.best_score,
             "evaluations": s.n_evaluations, "spread": s.score_spread}
            for i, s in enumerate(self.searches)
        ]
        return pd.DataFrame(rows).set_index("fold")

    @property
    def oos_accuracy(self) -> float:
        """Mean fold accuracy. Reported for continuity with the classification
        framing, but it is the weakest number in this object — a strategy can be
        53% accurate and profitable, or 60% accurate and lose money, depending
        entirely on whether the wins are bigger than the losses."""
        return float(self.folds["accuracy"].mean())

    def headline(self) -> dict[str, float]:
        """The numbers worth quoting, in the order worth quoting them."""
        s = self.backtest.stats
        b = self.backtest.benchmark_stats
        return {
            "sharpe": s["sharpe"],
            "cagr": s["cagr"],
            "max_drawdown": s["max_drawdown"],
            "calmar": s["calmar"],
            "n_trades": s.get("n_trades", float("nan")),
            "exposure": s.get("exposure", float("nan")),
            "oos_accuracy": self.oos_accuracy,
            "excess_sharpe_vs_hold": s["sharpe"] - b["sharpe"],
        }

    def __str__(self) -> str:
        rows = "\n".join(f"  {k:>22}: {v: .4f}" for k, v in self.headline().items())
        flag = ""
        if self.leakage is not None and not self.leakage.passed:
            flag = "\n  !! LEAKAGE DETECTED — see .leakage"
        return f"{self.strategy}\n{rows}{flag}"


def walk_forward(
    strategy: Strategy,
    ohlcv: pd.DataFrame,
    *,
    n_splits: int = 5,
    test_size: int | None = None,
    train_size: int | None = None,
    gap: int = 0,
    costs: CostModel | None = None,
    execution_lag: int = 1,
    allow_short: bool = False,
    run_diagnostics: bool = True,
    search: GridSearch | BayesSearch | None = None,
) -> EvaluationResult:
    """Fit and score ``strategy`` fold by fold, then backtest the stitched signal.

    Parameters
    ----------
    strategy:
        Any :class:`~csl.strategies.base.Strategy`. Refitted from scratch per fold.
    ohlcv:
        Bars with ``open, high, low, close, volume``, sorted, no duplicate index.
    n_splits, test_size, train_size, gap:
        Passed to :class:`~csl.cv.PurgedWalkForward`. ``train_size=None`` gives an
        expanding window.
    costs, execution_lag, allow_short:
        Passed to :func:`~csl.backtest.run_backtest`.
    run_diagnostics:
        Run :func:`~csl.diagnostics.leakage_report` on the assembled ``(X, y)``
        and attach it. Cheap relative to fitting, and catches the mistake that
        invalidates everything else.
    search:
        A :class:`~csl.tuning.GridSearch` or :class:`~csl.tuning.BayesSearch`. Supplying
        one makes the evaluation nested: the search runs inside each outer fold, on that
        fold's training slice only, using purged inner folds. The winning configuration
        is then fitted on the whole training slice and used to predict the test window.

        Cost scales as folds times candidates times inner folds, so five outer folds
        against a 24-point grid with three inner folds is 360 fits. That is the price of
        a tuning score that is not inflated by its own selection.

        ``None`` leaves the strategy's constructed parameters alone.

    Returns
    -------
    EvaluationResult

    Notes
    -----
    The backtest covers only the union of the test folds, so no part of the
    reported P&L comes from a period the model trained on. With the default
    ``n_splits=5`` that is roughly the last five sixths of the sample.
    """
    features = strategy.build_features(ohlcv)
    labels = strategy.build_labels(ohlcv)
    X, y, t_end = labels.align(features)

    report: LeakageReport | None = None
    if run_diagnostics:
        report = leakage_report(X, y, t_end)

    cv = PurgedWalkForward(
        n_splits=n_splits,
        test_size=test_size,
        train_size=train_size,
        gap=gap,
        t_end=t_end,
    )

    fold_rows: list[dict[str, Any]] = []
    signal_parts: list[pd.Series] = []
    searches: list[SearchResult] = []

    for fold, (train_pos, test_pos) in enumerate(cv.split(X)):
        X_train, y_train = X.iloc[train_pos], y.iloc[train_pos]
        X_test, y_test = X.iloc[test_pos], y.iloc[test_pos]

        chosen: dict[str, Any] = {}
        if search is not None:
            # The search sees this fold's training slice and nothing else. Its own inner
            # folds are purged, so a candidate cannot be rewarded for peeking either.
            found = search.search(strategy, X_train, y_train, t_end.iloc[train_pos])
            searches.append(found)
            chosen = found.best_params
            strategy.set_params(**chosen)

        strategy.fit(X_train, y_train)
        signal = strategy.predict_signal(X_test)
        signal_parts.append(signal)

        proba = (
            strategy.predict_proba(X_test) if hasattr(strategy, "predict_proba") else None
        )

        # Purging trims the tail of the training window, so the count is the gap
        # between the last surviving training bar and where the window would
        # otherwise have ended. Measuring holes *inside* the kept range instead
        # reports zero, because there are none.
        window_end = max(test_pos[0] - gap, 0)
        purged = int(window_end - (train_pos[-1] + 1))

        fold_rows.append(
            {
                "fold": fold,
                "train_start": X_train.index[0],
                "train_end": X_train.index[-1],
                "test_start": X_test.index[0],
                "test_end": X_test.index[-1],
                "n_train": len(X_train),
                "n_test": len(X_test),
                "purged": purged,
                **_classification_metrics(y_test, signal, proba),
                **({"chosen": chosen} if search is not None else {}),
            }
        )

    oos_signal = pd.concat(signal_parts).sort_index()
    if oos_signal.index.has_duplicates:  # pragma: no cover - folds are disjoint
        raise RuntimeError("overlapping test folds produced duplicate signal timestamps")

    close = ohlcv["close"].loc[oos_signal.index.min() : oos_signal.index.max()]
    # Bars inside the OOS window with no signal (deadband drops) are held flat.
    signal_for_bt = oos_signal.reindex(close.index).fillna(0.0)

    backtest = run_backtest(
        close,
        signal_for_bt,
        costs=costs,
        execution_lag=execution_lag,
        interval=strategy.interval,
        allow_short=allow_short,
    )

    return EvaluationResult(
        strategy=strategy.name,
        params=strategy.params(),
        folds=pd.DataFrame(fold_rows).set_index("fold"),
        oos_signal=oos_signal,
        oos_label=y.reindex(oos_signal.index),
        backtest=backtest,
        leakage=report,
        searches=searches,
        meta={
            "label": labels.name,
            "label_horizon": labels.horizon,
            "n_features": X.shape[1],
            "n_samples": len(X),
            "features": list(X.columns),
            "n_splits": n_splits,
            "interval": strategy.interval,
        },
    )


def compare_strategies(
    strategies: dict[str, Strategy],
    ohlcv: pd.DataFrame,
    **kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, EvaluationResult]]:
    """Evaluate several strategies on identical folds and costs.

    Returns ``(table, results)``. The table is sorted by Sharpe and carries a
    ``buy_and_hold`` row, because a trend strategy in a bull market beats zero
    without beating the asset.

    Every strategy sees the same ``kwargs``, so the comparison is apples to
    apples — that is the entire reason this function exists rather than a loop at
    the call site.
    """
    if not strategies:
        raise ValueError("strategies is empty")

    results = {name: walk_forward(s, ohlcv, **kwargs) for name, s in strategies.items()}

    rows: dict[str, dict[str, float]] = {}
    for name, res in results.items():
        row = dict(res.headline())
        row["leakage_flagged"] = float(res.leakage is not None and not res.leakage.passed)
        rows[name] = row

    first = next(iter(results.values())).backtest
    rows["buy_and_hold"] = {
        "sharpe": first.benchmark_stats["sharpe"],
        "cagr": first.benchmark_stats["cagr"],
        "max_drawdown": first.benchmark_stats["max_drawdown"],
        "calmar": first.benchmark_stats["calmar"],
        "n_trades": 1.0,
        "exposure": 1.0,
        "oos_accuracy": float("nan"),
        "excess_sharpe_vs_hold": 0.0,
        "leakage_flagged": 0.0,
    }

    table = pd.DataFrame(rows).T.sort_values("sharpe", ascending=False)
    return table, results


def _classification_metrics(
    y_true: pd.Series, signal: pd.Series, proba: pd.Series | None = None
) -> dict[str, float]:
    """Fold-level classification scores.

    ``signal`` may be a continuous position size, so its positive part is treated as a
    prediction of "up" for the discrete metrics and the raw value is used as the score
    for AUC.

    ``proba``, where the strategy exposes one, gives log loss. That is the metric worth
    watching on a problem like this: accuracy and F1 only see which side of a threshold a
    forecast landed on, whereas log loss is a proper scoring rule and penalises a model
    for being confidently wrong. A classifier can hold its accuracy steady while its log
    loss deteriorates badly, and only the second of those tells you the probabilities have
    stopped meaning anything.
    """
    y_pred = (signal > 0).astype("int8")
    common = dict(zero_division=0)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **common)),
        "recall": float(recall_score(y_true, y_pred, **common)),
        "f1": float(f1_score(y_true, y_pred, **common)),
    }
    # AUC is undefined when a fold's test window holds a single class, which
    # happens on short folds in trending markets.
    single_class = y_true.nunique() < 2
    out["roc_auc"] = float("nan") if single_class else float(roc_auc_score(y_true, signal))

    if proba is None or single_class:
        out["log_loss"] = float("nan")
    else:
        # labels= is required: a fold whose predictions all fall on one side would
        # otherwise make log_loss infer a single class and raise.
        out["log_loss"] = float(
            log_loss(y_true, proba.clip(1e-6, 1 - 1e-6), labels=[0, 1])
        )
    return out
