# crypto-signal-lab

A research harness for crypto trading signals that makes label leakage hard to
commit and impossible to hide.

The standard teaching example for "machine learning trading signals" reports
90–95% accuracy at predicting Bitcoin direction. That number is a bug. This
library reproduces the bug, detects it mechanically, and provides the plumbing to
do the exercise properly.

> Research software. Nothing here is financial advice, and no output is a
> recommendation to trade.

## The bug, concretely

The textbook setup defines its target as

```python
signal = (close.rolling(10).mean() > close.rolling(60).mean()).astype(int)
```

then feeds the model a feature matrix that includes `close.rolling(10).mean()`
under a different name. The label at time *t* is a deterministic function of a
feature measured at time *t*. The model scores 94% by rediscovering an inequality
it was handed — and forecasts nothing, because nothing about the target lies in
the future.

Three further problems travel with it: a shuffled `train_test_split` on
autocorrelated rolling-window data, hyperparameters tuned on a scaled matrix but
applied to an unscaled one, and a backtest with no transaction costs and no
execution lag.

`crypto-signal-lab` fixes all four and puts a test around each fix.

## What it does differently

| Concern | Textbook version | Here |
| --- | --- | --- |
| Target | `SMA10 > SMA60` at time *t* | forward return sign, or triple-barrier, at *t+h* |
| Features | price levels, unbounded | dimensionless — log ratios, z-scores, bounded oscillators |
| Scaling | `StandardScaler` on the full sample | rolling windows only; nothing fitted outside a fold |
| Splitting | `train_test_split(shuffle=True)` | purged walk-forward keyed on label end times |
| Execution | signal and fill on the same close | mandatory ≥1-bar lag |
| Costs | none | fees + slippage required, retail-realistic defaults |
| Equity | `returns.cumsum()` | `(1 + returns).cumprod()` |
| Benchmark | a dummy classifier | buy-and-hold **and** the plain crossover rule |
| Leakage | noticed by eye, sometimes | three automated checks in CI |

## Start here

**[notebooks/01-leakage-audit.ipynb](notebooks/01-leakage-audit.ipynb)** — the full
audit, executed with outputs: reproducing the textbook 99.7%, showing exactly where
it comes from, isolating the shuffled-split bug separately, and rebuilding the model
honestly. Six figures, and every number below is computed in it.

## Results on real BTC

`cd core && python scripts/demo.py` — BTC-USD daily, Coinbase, 1,825 bars from
2021-08-12 to 2026-08-10, 5-fold purged walk-forward, 10 bps fee + 5 bps slippage
per side:

| Strategy | Sharpe | CAGR | Max DD | Trades | Accuracy | Leak |
| --- | --- | --- | --- | --- | --- | --- |
| **buy_and_hold** | **1.02** | 44.3% | −53.1% | 1 | — | — |
| rf_leaky (textbook setup) | 0.87 | 26.6% | −40.3% | 29 | **99.5%** | ⚠️ FAIL |
| sma_crossover | 0.57 | 14.8% | −39.0% | 35 | 49.8% | pass |
| rf_honest | 0.05 | 0.1% | −6.3% | 210 | 50.1% | pass |

Read the top two rows together. The leaky model is **99.5% accurate** and still
returns less than holding BTC and doing nothing — because 99.5% accuracy at
restating today's moving-average state says nothing about tomorrow's price. Close
the leak and accuracy falls to 50.1%, which is the honest difficulty of the
problem.

The other finding is that nothing here beats buy-and-hold over this window. That
is the correct result for daily trend signals on BTC across 2021–2026, and it is
reported rather than tuned away.

Expect out-of-sample accuracy in the low fifties once the leak is closed. That is
what daily crypto direction actually offers.

## Repository layout

```text
crypto-signal-lab/
├─ core/          the `csl` research library — features, labels, CV, backtest
├─ notebooks/     research writeups built on core
├─ api/           FastAPI service + live Coinbase feed
└─ web/           Next.js single page (planned)
```

`core/` has no dependency on anything above it, which is the point: the research
harness has to be verifiable on its own, and the API is a thin layer over it rather
than a second implementation. The comparison table the API serves is
number-for-number the one in the notebook.

See [api/README.md](api/README.md) for endpoints and configuration.

```bash
cd api && csl-api --reload      # http://127.0.0.1:8000/docs
```

## Install

```bash
git clone https://github.com/<you>/crypto-signal-lab
cd crypto-signal-lab/core
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pytest
```

## Use

```python
from csl import load_cached, walk_forward
from csl.backtest import CostModel
from csl.strategies import RandomForestDirection, SmaCrossover
from csl.evaluate import compare_strategies

bars = load_cached("BTC-USD", interval="1d")     # Coinbase public API, cached locally

table, results = compare_strategies(
    {
        "forest": RandomForestDirection(horizon=5, deadband_bps=20),
        "crossover": SmaCrossover(10, 60),        # the baseline to beat
    },
    bars,
    n_splits=5,
    costs=CostModel(fee_bps=10, slippage_bps=5),
)
print(table)                                      # includes a buy_and_hold row
print(results["forest"].folds)                    # per-fold windows and metrics
print(results["forest"].leakage)                  # diagnostics, PASS/FAIL
```

To see the failure mode rather than read about it:

```python
from csl.strategies import LeakyForestDemo

leaky = walk_forward(LeakyForestDemo(), bars)
print(leaky.oos_accuracy)      # ~0.99
print(leaky.leakage)           # FAIL — contemporaneous label, and names the culprit feature
print(leaky.headline())        # the P&L that 99% "accuracy" actually buys
```

## Modules

All under `core/src/csl/`.

| Module | Responsibility |
| --- | --- |
| `csl.features` | causal, scale-free indicators; `build_features` |
| `csl.labels` | forward-looking targets carrying `t_end`, the time each outcome is known |
| `csl.cv` | `PurgedWalkForward`, `PurgedKFold` — purge and embargo on `t_end` |
| `csl.backtest` | cost- and lag-aware vectorised backtester |
| `csl.metrics` | Sharpe, Sortino, Calmar, drawdown, turnover |
| `csl.diagnostics` | `future_perturbation_test`, `truncation_test`, `leakage_report` |
| `csl.evaluate` | `walk_forward`, `compare_strategies` — the only scoring path |
| `csl.strategies` | plugin registry and built-ins |
| `csl.data` | Coinbase candles, Parquet cache, synthetic bars |

### `t_end` is the load-bearing idea

Every label carries the timestamp at which its outcome becomes known. A 10-bar
forward label at Monday resolves on the following Thursday, so any training sample
within that span has already observed part of the test period. `csl.cv` uses
`t_end` to drop exactly those rows — impossible if a label is just a bare column
of 0s and 1s, which is why the labels API returns a `LabelSet` rather than a
Series.

## The three leakage checks

```python
from csl.diagnostics import future_perturbation_test, truncation_test, leakage_report
```

- **`future_perturbation_test`** — rewrite every bar after *t*, rebuild, assert the
  features at *t* did not move. Catches `shift(-1)`, centred windows, `bfill`.
- **`truncation_test`** — recompute on history truncated at *t*, assert row *t* is
  unchanged. Catches full-sample scalers and expanding statistics: the live value
  must equal the backtest value for the same bar.
- **`leakage_report`** — on an assembled `(X, y, t_end)`, flag a label that resolves
  no later than its features, and flag any single feature that reproduces the label
  under a depth-3 tree.

The first two run against **every registered strategy** in the shared test suite,
so a contributed strategy that leaks fails CI without anyone reviewing it by hand.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Adding a strategy is the main path:

```python
from csl.strategies import Strategy, register

@register("my_idea")
class MyIdea(Strategy):
    def build_features(self, ohlcv): ...      # must be causal — tested
    def build_labels(self, ohlcv): ...        # must be forward-looking — tested
    def fit(self, X, y): ...                  # refit from scratch, no carried state
    def predict_signal(self, X): ...          # target position; do NOT shift
```

Import it once and the shared contract tests pick it up automatically. Everything
downstream — splitting, purging, costs, reporting — is shared, which is what makes
the comparison table meaningful.

Two house rules:

1. **Run your idea against `synthetic_ohlcv()` first.** It has no exploitable
   structure by construction. A Sharpe above ~1 there means the result came from
   the harness, not the market.
2. **Beat `SmaCrossover` through the same harness, or say you didn't.** Beating a
   dummy classifier on accuracy is not an achievement; beating a four-line rule on
   cost-aware risk-adjusted return is.

## Provenance

Written from scratch. The techniques — moving-average crossovers, RSI, random
forests, Bayesian hyperparameter optimisation, purged cross-validation — are
standard and publicly documented; see the references below. No third-party course
material is reproduced here.

- Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley 2018 —
  purging, embargo, triple-barrier labelling.
- Snoek, Larochelle & Adams, "Practical Bayesian Optimization of Machine Learning
  Algorithms", *NeurIPS* 25, 2012.
- Bergstra et al., "Algorithms for Hyper-parameter Optimization", *NeurIPS* 24, 2011.

## Licence

MIT. Market data fetched at runtime belongs to the exchange that served it and is
not redistributed — `data/cache/` is gitignored deliberately.
