# crypto-signal-lab

A research harness for crypto trading signals, built so that label leakage is hard to
commit and impossible to hide.

The project started life as a graduate financial-engineering exercise on machine
learning for trading signals, the familiar one where you train a classifier to predict
Bitcoin's direction and it comes back with accuracy in the low nineties. As a tour of
the pipeline the exercise does its job well: moving averages, technical features,
model selection, hyperparameter search. What it leaves open is the question of why
that accuracy figure is so high, and what you find if you go looking.

This repository is what I found. It keeps the same construction, follows the number
back to its source, and builds out the tooling the question turns out to need:
forward-looking labels, purged cross-validation, cost-aware backtesting, and leakage
checks that run automatically. The conclusion is a good deal less flattering than 94%,
and considerably more useful.

> Research and educational software. Nothing here is financial advice, and no output
> is a recommendation to trade.

## Where the number comes from

The construction defines its target like this:

```python
signal = (close.rolling(10).mean() > close.rolling(60).mean()).astype(int)
```

and then hands the model a feature matrix that contains `close.rolling(10).mean()`
under a different name. Because the label at time *t* is a deterministic function of a
feature measured at the same instant, the model reaches 94% by rediscovering an
inequality it was given. It forecasts nothing at all, since nothing about the target
lies in the future.

None of this is an obscure trap. The same construction turns up across textbooks,
tutorials and blog posts, and it is genuinely difficult to spot, because accuracy on a
contemporaneous label looks identical to accuracy on a forecast. Three further
problems tend to travel with it: a shuffled `train_test_split` applied to
autocorrelated rolling-window features, hyperparameters tuned on a scaled matrix and
then applied to an unscaled one, and a backtest that charges nothing to trade and
fills at a price nobody could have traded at.

`crypto-signal-lab` addresses all four and puts a test around each one, so that the
mistakes become hard to repeat rather than merely documented somewhere.

## What it does differently

| Concern | The standard construction | Here |
| --- | --- | --- |
| Target | `SMA10 > SMA60` at time *t* | forward return sign, or triple-barrier, at *t+h* |
| Features | price levels, unbounded | dimensionless: log ratios, z-scores, bounded oscillators |
| Scaling | `StandardScaler` on the full sample | rolling windows only; nothing fitted outside a fold |
| Splitting | `train_test_split(shuffle=True)` | purged walk-forward keyed on label end times |
| Execution | signal and fill on the same close | at least one bar of lag, enforced |
| Costs | none | fees and slippage required, with retail-realistic defaults |
| Equity | `returns.cumsum()` | `(1 + returns).cumprod()` |
| Benchmark | a dummy classifier | buy-and-hold, plus the plain crossover rule |
| Leakage | spotted by eye, sometimes | three automated checks in CI |

## Start here

[notebooks/01-leakage-audit.ipynb](notebooks/01-leakage-audit.ipynb) is the full
audit, executed with its outputs intact. It reproduces the 99.7%, shows exactly where
that figure comes from, isolates the shuffled-split problem separately, and then
rebuilds the model honestly. Six figures, and every number below is computed in it.

## Results on real BTC

From `make demo`, using daily BTC-USD candles from Coinbase: 1,825 bars covering
2021-08-12 to 2026-08-10, five-fold purged walk-forward, 10 bps fee plus 5 bps
slippage per side.

| Strategy | Sharpe | CAGR | Max DD | Trades | Accuracy | Leak |
| --- | --- | --- | --- | --- | --- | --- |
| buy_and_hold | 1.02 | 44.3% | −53.1% | 1 | n/a | n/a |
| rf_leaky (the original construction) | 0.87 | 26.6% | −40.3% | 29 | 99.5% | fails |
| sma_crossover | 0.57 | 14.8% | −39.0% | 35 | 49.8% | passes |
| rf_honest | 0.05 | 0.1% | −6.3% | 210 | 50.1% | passes |

The top two rows are worth reading together. A model that is 99.5% accurate still
returns less than buying Bitcoin and leaving it alone, because being 99.5% accurate
about today's moving-average state tells you nothing whatsoever about tomorrow's
price. Close the leak and accuracy drops to 50.1%, which is the honest difficulty of
the problem.

The other finding is that nothing here beats buy-and-hold over this window. For daily
trend signals on BTC across 2021 to 2026 that is the correct answer, and it gets
reported rather than tuned away.

## Repository layout

```text
crypto-signal-lab/
├─ core/          the `csl` research library: features, labels, CV, backtest
├─ notebooks/     research writeups built on core
├─ api/           FastAPI service and the live Coinbase feed
├─ web/           Next.js single-page dashboard
├─ nginx/         reverse proxy, so all of it shares one origin
├─ docker-compose.yml
└─ Makefile       run `make help`
```

Nothing in `core/` depends on anything above it, which is deliberate. The research
harness has to stand up to inspection on its own, and the API is a thin layer over it
rather than a second implementation of the same ideas. The comparison table the API
serves is number for number the one in the notebook.

For detail, see [api/README.md](api/README.md) on the endpoints and
[web/README.md](web/README.md) on the dashboard.

The dashboard keeps live and per-bar information visibly apart. Price and the
distance-to-crossover meter move with every tick, while the signal is stamped with the
bar it came from and does not track price at all. Blurring those two would imply the
model is reacting when it cannot be.

## Run the whole thing

```bash
git clone https://github.com/<you>/crypto-signal-lab
cd crypto-signal-lab
make hosts     # once, adds csl.local and api.csl.local to /etc/hosts (asks for sudo)
make up        # builds and starts the stack
```

| What | Where |
| --- | --- |
| Dashboard | http://csl.local:8080 |
| API docs | http://api.csl.local:8080/docs |
| No hosts entry yet | http://127.0.0.1:8080 |

`make help` lists every target. The ones you will actually use:

```bash
make test        # core's 100 tests, api's 60, plus web typecheck and lint, in containers
make logs        # tail the stack
make demo        # print the comparison table from inside the container
make notebook    # JupyterLab with csl installed, on :8888
make down        # stop, keeping the market-data cache
make clean       # stop and delete the cached data too
```

One caveat on macOS: reach for `127.0.0.1` rather than `localhost`, because macOS
resolves `localhost` to `::1` first and both OrbStack and Docker Desktop reset
IPv6-forwarded connections. Entries in `/etc/hosts` are IPv4, so `csl.local` is
unaffected.

### Or natively, without Docker

Quicker if you are iterating, since pytest and Next's hot reload both beat a rebuild.

```bash
make setup-native      # creates the venvs and installs everything
make dev               # prints the two-terminal workflow
```

If all you want is the research library:

```bash
cd core
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,notebooks]"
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
print(results["forest"].leakage)                  # diagnostics, pass or fail
```

If you would rather see the failure mode than read about it:

```python
from csl.strategies import LeakyForestDemo

leaky = walk_forward(LeakyForestDemo(), bars)
print(leaky.oos_accuracy)      # about 0.99
print(leaky.leakage)           # fails, and names the culprit feature
print(leaky.headline())        # the P&L that 99% "accuracy" actually buys
```

## Modules

All under `core/src/csl/`.

| Module | Responsibility |
| --- | --- |
| `csl.features` | causal, scale-free indicators, via `build_features` |
| `csl.labels` | forward-looking targets carrying `t_end`, the time each outcome is known |
| `csl.cv` | `PurgedWalkForward` and `PurgedKFold`, purging and embargoing on `t_end` |
| `csl.backtest` | vectorised backtester that knows about costs and execution lag |
| `csl.metrics` | Sharpe, Sortino, Calmar, drawdown, turnover |
| `csl.diagnostics` | `future_perturbation_test`, `truncation_test`, `leakage_report` |
| `csl.evaluate` | `walk_forward` and `compare_strategies`, the only scoring path |
| `csl.strategies` | plugin registry and built-ins |
| `csl.data` | Coinbase candles, Parquet cache, synthetic bars |

### Why `t_end` carries the weight

Every label knows the timestamp at which its own outcome becomes known. A 10-bar
forward label attached to Monday only resolves on the following Thursday, which means
any training sample within that span has already seen part of the test period. `csl.cv`
uses `t_end` to drop precisely those rows, and it could not do so if a label were just
a bare column of zeros and ones. That is why the labels API hands back a `LabelSet`
rather than a Series.

## The three leakage checks

```python
from csl.diagnostics import future_perturbation_test, truncation_test, leakage_report
```

`future_perturbation_test` rewrites every bar after *t*, rebuilds, and asserts that the
features at *t* did not move. It catches `shift(-1)`, centred windows and `bfill`.

`truncation_test` recomputes on history truncated at *t* and asserts that row *t* is
unchanged. This is the check that catches full-sample scalers and expanding statistics,
and the property it enforces matters in production too: the value your model sees today
has to equal the value your backtest sees for the same bar a year from now.

`leakage_report` works on an assembled `(X, y, t_end)`. It flags a label that resolves
no later than the features predicting it, and any single feature that can reproduce the
label under a depth-3 tree.

The first two run against every registered strategy in the shared test suite, so a
contributed strategy that leaks will fail CI without anyone reviewing it by hand.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Adding a strategy is the main way in:

```python
from csl.strategies import Strategy, register

@register("my_idea")
class MyIdea(Strategy):
    def build_features(self, ohlcv): ...      # must be causal, and this is tested
    def build_labels(self, ohlcv): ...        # must be forward-looking, also tested
    def fit(self, X, y): ...                  # refit from scratch, carry no state
    def predict_signal(self, X): ...          # target position, and do not shift it
```

Import it once and the shared contract tests pick it up on their own. Splitting,
purging, costs and reporting are all shared, which is what makes the comparison table
worth reading in the first place.

Two house rules. Run your idea against `synthetic_ohlcv()` before anything else,
because it has no exploitable structure by construction and a Sharpe much above 1
there means the result came from the harness rather than the market. Then beat
`SmaCrossover` through the same harness, or say plainly that you did not. Beating a
dummy classifier on accuracy is no achievement; beating a four-line rule on
cost-aware, risk-adjusted return is.

## Provenance

The starting point was a lesson from a graduate financial-engineering programme
covering classifier-based trading signals on Bitcoin. This repository reproduces none
of that material. It is an independent implementation written from scratch, extending
the topic in the direction the lesson raises without pursuing: where the accuracy
comes from, how to detect it mechanically, and what the honest result looks like once
it has been removed.

The techniques involved are long established and publicly documented, including
moving-average crossovers, RSI, random forests, Bayesian hyperparameter optimisation,
purged cross-validation and triple-barrier labelling. The primary sources are below.

- Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley 2018, on
  purging, embargo and triple-barrier labelling.
- Snoek, Larochelle and Adams, "Practical Bayesian Optimization of Machine Learning
  Algorithms", *NeurIPS* 25, 2012.
- Bergstra, Bardenet, Bengio and Kégl, "Algorithms for Hyper-parameter Optimization",
  *NeurIPS* 24, 2011.

## Licence

MIT. Market data fetched at runtime belongs to the exchange that served it and is not
redistributed here, which is why `data/cache/` is gitignored on purpose.
