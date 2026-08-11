# core, the `csl` research library

This is the pure-Python research harness: features, labels, cross-validation,
backtesting and leakage diagnostics. No web framework, no network calls at import
time, no global state. Everything above it in the repository depends on this, and
never the other way round.

The [project README](../README.md) covers the motivation and the results.

## Install

```bash
cd core
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,notebooks]"

pytest                      # 144 tests, and they run fully offline
ruff check . ../notebooks   # ruff reads notebook code cells too
```

Three extras are available. `data` adds `httpx` and `pyarrow` for fetching and caching
candles, `notebooks` adds the plotting and Jupyter stack, and `dev` adds pytest and
ruff. Drop `notebooks` if you only want the library itself.

## Layout

```text
core/
├─ src/csl/
│  ├─ features.py     causal, dimensionless indicators
│  ├─ labels.py       forward-looking targets carrying t_end
│  ├─ cv.py           PurgedWalkForward, PurgedKFold
│  ├─ backtest.py     execution lag and costs, both mandatory
│  ├─ metrics.py      Sharpe, Sortino, Calmar, drawdown, turnover
│  ├─ diagnostics.py  the three leakage checks
│  ├─ tuning.py       GridSearch, BayesSearch, scored on purged inner folds
│  ├─ evaluate.py     walk_forward, compare_strategies
│  ├─ data.py         Coinbase candles, Parquet cache, synthetic bars
│  └─ strategies/     plugin registry and built-ins
├─ tests/
└─ scripts/demo.py    runs the honest and leaky setups side by side
```

## Smoke test

```bash
python scripts/demo.py --synthetic   # offline
python scripts/demo.py               # five years of daily BTC-USD from Coinbase
```

Anything fetched gets cached to `core/data/cache/`, which is gitignored. The code is
MIT licensed but the exchange's data is not ours to redistribute.

## Dependency direction

`csl` has to stay importable with nothing installed beyond `numpy`, `pandas` and
`scikit-learn`. Both `httpx` and `pyarrow` are optional extras sitting behind lazy
imports, so the research core keeps working in an environment that cannot reach an
exchange at all. That is also why the test suite runs on synthetic bars and never
touches the network.
