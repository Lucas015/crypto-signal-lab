"""crypto-signal-lab — a leakage-free research harness for crypto trading signals.

The library exists because the standard teaching example for "ML trading signals"
contains a label leak that inflates accuracy into the nineties while predicting
nothing. Everything here is arranged so that mistake, and the family of mistakes
around it, is hard to make and easy to detect:

* :mod:`csl.features` — causal, dimensionless features. No full-sample scaling.
* :mod:`csl.labels`   — forward-looking targets that carry ``t_end``, the time
  their outcome becomes known.
* :mod:`csl.cv`       — splitters that purge on ``t_end``. No shuffling.
* :mod:`csl.backtest` — execution lag and trading costs are required, not optional.
* :mod:`csl.diagnostics` — three mechanical leakage tests, runnable in CI.
* :mod:`csl.evaluate` — walk-forward as the only scoring path.
* :mod:`csl.tuning`   — grid and Bayesian search, nested so selection cannot inflate the
  reported score.

Quick start
-----------
>>> from csl import synthetic_ohlcv, walk_forward
>>> from csl.strategies import RandomForestDirection, SmaCrossover
>>> bars = synthetic_ohlcv(1500)
>>> result = walk_forward(RandomForestDirection(), bars, n_splits=5)
>>> print(result)

Nothing in this package is financial advice, and no result it produces is a
recommendation to trade.
"""

from csl.backtest import BacktestResult, CostModel, run_backtest
from csl.cv import PurgedKFold, PurgedWalkForward
from csl.data import fetch_coinbase_candles, load_cached, normalize_ohlcv, synthetic_ohlcv
from csl.diagnostics import (
    CausalityViolation,
    LeakageReport,
    future_perturbation_test,
    leakage_report,
    truncation_test,
)
from csl.evaluate import EvaluationResult, compare_strategies, walk_forward
from csl.features import FEATURE_SPEC, build_features
from csl.labels import (
    LabelSet,
    forward_direction,
    forward_return,
    legacy_crossover_signal,
    triple_barrier,
)
from csl.metrics import performance_stats
from csl.tuning import BayesSearch, GridSearch, SearchResult

__version__ = "0.1.0"

__all__ = [
    "BacktestResult",
    "BayesSearch",
    "CausalityViolation",
    "CostModel",
    "EvaluationResult",
    "FEATURE_SPEC",
    "GridSearch",
    "LabelSet",
    "LeakageReport",
    "PurgedKFold",
    "PurgedWalkForward",
    "SearchResult",
    "__version__",
    "build_features",
    "compare_strategies",
    "fetch_coinbase_candles",
    "forward_direction",
    "forward_return",
    "future_perturbation_test",
    "leakage_report",
    "legacy_crossover_signal",
    "load_cached",
    "normalize_ohlcv",
    "performance_stats",
    "run_backtest",
    "synthetic_ohlcv",
    "triple_barrier",
    "truncation_test",
    "walk_forward",
]
