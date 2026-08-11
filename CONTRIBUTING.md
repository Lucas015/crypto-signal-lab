# Contributing

Contributions welcome. The bar is not "did it make money" — it is "is the result
honest". A well-constructed strategy that loses to buy-and-hold is a useful
contribution and will be merged; an impressive-looking one that leaks will not.

## Setup

Docker is the fastest way in — one command, nothing installed on your machine:

```bash
make hosts   # once: adds csl.local + api.csl.local to /etc/hosts
make up      # http://csl.local:8080  (or http://127.0.0.1:8080)
make test    # core + api + web, all in containers
```

`make help` lists everything. For tight iteration the native loop is faster, since
pytest and Next's HMR both beat a rebuild:

```bash
make setup-native   # creates the venvs, installs everything
make dev            # prints the two-terminal workflow
```

If you only want the research library:

```bash
cd core
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,notebooks]"
pytest && ruff check . ../notebooks
```

Ruff reads notebook code cells, so the notebooks are held to the same rules as the
library — lint them before pushing.

## Adding a strategy

This is the main contribution path. Create a module under
`core/src/csl/strategies/`, register the class, and import it from
`strategies/__init__.py`:

```python
from csl.strategies import Strategy, register

@register("my_idea")
class MyIdea(Strategy):
    interval = "1d"

    def build_features(self, ohlcv):   # causal, dimensionless
        ...

    def build_labels(self, ohlcv):     # must return a LabelSet with t_end
        ...

    def fit(self, X, y):               # rebuild state from scratch every call
        ...
        return self

    def predict_signal(self, X):       # target position; do NOT shift
        ...
```

Once registered, the shared contract tests pick it up automatically —
`test_causality.py` runs both causality checks against your feature builder, and
`test_evaluate.py` runs a full walk-forward. You do not need to write those.

### Four rules the tests enforce

1. **Features at bar *t* may only use bars ≤ *t*.** No `shift(-1)`, no
   `center=True`, no `bfill`, no statistic fitted on the full sample. If you need
   standardisation, use `rolling_zscore` or fit the scaler inside `fit`.
2. **Labels must be forward-looking and must carry `t_end`.** Return one of the
   builders in `csl.labels`, or construct a `LabelSet` whose `t_end` is the
   honest time each outcome becomes known. Purging depends on it.
3. **`fit` must not accumulate state.** The harness refits per fold; anything
   surviving between calls is leakage from the future into the past.
4. **`predict_signal` must not shift its output.** The backtester applies the
   execution lag. Shifting twice quietly makes results worse, not better, which
   is the harder bug to notice.

## Before you open a PR

Run your strategy against synthetic data first:

```python
from csl import synthetic_ohlcv, walk_forward
result = walk_forward(MyIdea(), synthetic_ohlcv(1800), n_splits=5)
print(result.headline())
```

`synthetic_ohlcv` is geometric Brownian motion with volatility regimes. It has
**no exploitable structure by construction**. A Sharpe above ~1 there means the
result came from the harness or from overfitting, not from the market — find out
which before submitting.

Then report the real numbers on BTC:

```bash
cd core && python scripts/demo.py
```

Include the output in your PR description, `SmaCrossover` and `buy_and_hold` rows
intact. If your strategy loses to holding BTC, say so — most do, and the table is
more credible for showing it.

## What gets rejected

- Any strategy where `leakage_flagged` is 1 (other than the deliberate
  `rf_leaky_demo` baseline, which the test suite pins in place).
- Results reported without costs, or with `execution_lag=0`.
- A comparison against only a dummy classifier. Beat the crossover rule or
  state plainly that you didn't.
- Hyperparameters tuned across the full sample and then reported as
  out-of-sample. Tune inside a fold, or tune on an early slice you then exclude.
- Accuracy quoted without the majority-class baseline beside it.

## Commit messages

```text
[:<Emoji>: ][<Type>[(<Scope>)]: ]<Subject>

[<Message Body>]

[<Message Footer>]
```

Subject in the imperative mood, no trailing full stop. Body explains *why* the
change was made — the diff already shows what. Footer carries test results, issue
references, and `BREAKING CHANGE:` notes.

| Emoji | Type | Use for |
| --- | --- | --- |
| `:sparkles:` | `feat` | a new capability |
| `:bug:` | `fix` | a defect |
| `:truck:` | `refactor` | moving or renaming files |
| `:recycle:` | `refactor` | restructuring without behaviour change |
| `:white_check_mark:` | `test` | tests only |
| `:memo:` | `docs` | documentation only |
| `:wrench:` | `ci` / `chore` | config, tooling, workflows |
| `:zap:` | `perf` | performance |

Scopes follow the repo layout: `core`, `api`, `web`, `notebooks`, `repo`, or a
module name such as `core/cv`.

```text
:bug: fix(core/cv): purge on label end times, not fold boundaries

The purged column measured gaps inside the kept training range rather than
removals at its tail, so it reported 0 on every fold and the embargo looked
inert when it was working.

Tests: 100 passing.
```

## Reporting a leak

If you find a leak in existing code — including one the diagnostics miss — open an
issue with a failing test. A new detector that catches a class of mistake the
current three don't is the most valuable contribution to this repo.
