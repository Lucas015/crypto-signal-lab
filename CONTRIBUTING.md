# Contributing

Contributions are welcome. The bar is not "did it make money", it is "is the result
honest". A well-constructed strategy that loses to buy-and-hold is a useful
contribution and will be merged. An impressive-looking one that leaks will not.

## Setup

Docker is the fastest way in, since it needs nothing installed on your machine:

```bash
make hosts   # once, adds csl.local and api.csl.local to /etc/hosts
make up      # http://csl.local:3200, or http://127.0.0.1:3200
make test    # core, api and web, all in containers
```

The stack publishes one port, 3200 by default. If that clashes with something you already
have running, move it with `CSL_PORT=3300 make up` or put `CSL_PORT=3300` in `.env`.
Nothing else needs stopping.

`make help` lists everything. If you are iterating, the native loop is quicker, because
pytest and Next's hot reload both beat a rebuild:

```bash
make setup-native   # creates the venvs and installs everything
make dev            # prints the two-terminal workflow
```

And if you only want the research library:

```bash
cd core
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,notebooks]"
pytest && ruff check . ../notebooks
```

Ruff reads notebook code cells, so notebooks are held to the same rules as the library.
Lint them before pushing.

One thing to know before you change the web layer: the published site has no backend. The
Python runs as a scheduled job and writes static JSON, and the browser talks to Coinbase
directly for live price. `make up` gives you the full live service locally, so a feature
that depends on calling the API at request time will work for you and not for anyone
reading the published version. The [Deployment section of the README](README.md#deployment)
covers why.

## How a change gets in

`development` is protected, so nothing lands on it directly. The flow is:

```bash
git switch -c my-idea        # branch off development
# work, commit
git push -u origin my-idea
```

Then open a pull request against `development`. CI runs on the PR: both test suites, ruff
over the library and the notebooks, the web typecheck and lint, a Docker build, and the
leakage gate. All of them have to pass, and the PR needs an approving review, before it can
be merged.

Merging is what deploys. The `publish` workflow fires on a push to `development`, which a
merge is, so an approved and merged PR rebuilds the data and ships the site without anyone
doing anything further.

The leakage gate is worth knowing about before you push rather than after. It runs the
causality checks against *every* registered strategy, including yours, so a feature builder
that looks at future data fails the PR without a human having to spot it.

## Adding a strategy

This is the main contribution path. Create a module under `core/src/csl/strategies/`,
register the class, and import it from `strategies/__init__.py`:

```python
from csl.strategies import Strategy, register

@register("my_idea")
class MyIdea(Strategy):
    interval = "1d"

    def build_features(self, ohlcv):   # causal and dimensionless
        ...

    def build_labels(self, ohlcv):     # must return a LabelSet carrying t_end
        ...

    def fit(self, X, y):               # rebuild state from scratch on every call
        ...
        return self

    def predict_signal(self, X):       # target position, and do not shift it
        ...

    def tuning_grid(self):             # optional, and empty means not tunable
        return {"max_depth": [2, 4, 8]}
```

If you declare a search space, `set_params` has to be able to apply it, which means every
name in the space must appear in `params()`. A typo raises rather than silently setting an
attribute nobody reads, because a parameter the search cannot actually change is one it
will conclude does not matter.

Once it is registered the shared contract tests pick it up automatically.
`test_causality.py` runs both causality checks against your feature builder and
`test_evaluate.py` runs a full walk-forward, so you do not need to write either.

### Four rules the tests enforce

1. **Features at bar *t* may only use bars up to *t*.** No `shift(-1)`, no
   `center=True`, no `bfill`, and no statistic fitted on the full sample. If you need
   standardisation, either use `rolling_zscore` or fit the scaler inside `fit`.
2. **Labels must be forward-looking and must carry `t_end`.** Return one of the builders
   in `csl.labels`, or construct a `LabelSet` whose `t_end` is the honest time each
   outcome becomes known. Purging depends on it entirely.
3. **`fit` must not accumulate state.** The harness refits per fold, so anything that
   survives between calls is leakage from the future into the past.
4. **`predict_signal` must not shift its output.** The backtester applies the execution
   lag. Shifting twice makes results quietly worse rather than obviously broken, which
   is the harder bug to notice.

## Before you open a PR

Run your strategy against synthetic data first:

```python
from csl import synthetic_ohlcv, walk_forward
result = walk_forward(MyIdea(), synthetic_ohlcv(1800), n_splits=5)
print(result.headline())
```

`synthetic_ohlcv` is geometric Brownian motion with volatility regimes and it has no
exploitable structure by construction. A Sharpe much above 1 there means the result came
from the harness or from overfitting rather than from the market, so work out which
before submitting.

Then report the real numbers on BTC:

```bash
make demo
```

Include the output in your PR description with the `SmaCrossover` and `buy_and_hold`
rows intact. If your strategy loses to holding BTC, say so. Most do, and the table is
more credible for showing it.

## What gets rejected

- Any strategy where `leakage_flagged` is 1, other than the deliberate `rf_leaky_demo`
  baseline, which the test suite pins in place.
- Results reported without costs, or with `execution_lag=0`.
- A comparison against only a dummy classifier. Beat the crossover rule or state
  plainly that you did not.
- Hyperparameters tuned across the full sample and then reported as out-of-sample. Pass a
  search to `walk_forward` so the tuning is nested, or tune on an early slice you then
  exclude. Reporting a search's own best score as a performance estimate is worth about
  four points of accuracy on this data, measured in the notebook.
- Accuracy quoted without the majority-class baseline beside it.

## Commit messages

```text
[:<Emoji>: ][<Type>[(<Scope>)]: ]<Subject>

[<Message Body>]

[<Message Footer>]
```

Subject in the imperative mood, with no trailing full stop. The body explains why the
change was made, since the diff already shows what. The footer carries test results,
issue references and any `BREAKING CHANGE:` note.

| Emoji | Type | Use for |
| --- | --- | --- |
| `:sparkles:` | `feat` | a new capability |
| `:bug:` | `fix` | a defect |
| `:truck:` | `refactor` | moving or renaming files |
| `:recycle:` | `refactor` | restructuring without a behaviour change |
| `:whale:` | `feat` | containers and infrastructure |
| `:white_check_mark:` | `test` | tests only |
| `:memo:` | `docs` | documentation only |
| `:wrench:` | `ci` or `chore` | config, tooling, workflows |
| `:zap:` | `perf` | performance |

Scopes follow the repository layout: `core`, `api`, `web`, `notebooks`, `repo`, or a
module name such as `core/cv`.

```text
:bug: fix(core/cv): purge on label end times, not fold boundaries

The purged column measured gaps inside the kept training range rather than
removals at its tail, so it reported 0 on every fold and the embargo looked
inert when it was working.

Tests: 100 passing.
```

## Reporting a leak

If you find a leak in existing code, including one the diagnostics miss, open an issue
with a failing test. A new detector that catches a class of mistake the current three
do not is the most valuable contribution anyone can make to this repository.
