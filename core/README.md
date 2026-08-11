# core — the `csl` research library

The pure-Python research harness: features, labels, cross-validation, backtesting,
leakage diagnostics. No web framework, no network calls at import time, no global
state. Everything above it — the API, the notebooks, the front end — depends on
this and not the other way around.

See the [project README](../README.md) for the motivation and the results.

## Install

```bash
cd core
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"

pytest          # 100 tests, fully offline
ruff check .
```

## Layout

```
core/
├─ src/csl/
│  ├─ features.py     causal, dimensionless indicators
│  ├─ labels.py       forward-looking targets carrying t_end
│  ├─ cv.py           PurgedWalkForward, PurgedKFold
│  ├─ backtest.py     execution lag + costs, mandatory
│  ├─ metrics.py      Sharpe, Sortino, Calmar, drawdown, turnover
│  ├─ diagnostics.py  the three leakage checks
│  ├─ evaluate.py     walk_forward, compare_strategies
│  ├─ data.py         Coinbase candles, Parquet cache, synthetic bars
│  └─ strategies/     plugin registry and built-ins
├─ tests/
└─ scripts/demo.py    run the honest and leaky setups side by side
```

## Smoke test

```bash
python scripts/demo.py --synthetic   # offline
python scripts/demo.py               # 5y daily BTC-USD from Coinbase
```

Fetched market data is cached to `core/data/cache/` and is gitignored — the code
is MIT, the exchange's data is not ours to redistribute.

## Dependency direction

`csl` must stay importable with nothing but `numpy`, `pandas` and `scikit-learn`
installed. `httpx` and `pyarrow` are optional extras behind lazy imports, so the
research core keeps working in an environment that cannot reach an exchange —
which is also why the test suite runs on synthetic bars and never touches the
network.
