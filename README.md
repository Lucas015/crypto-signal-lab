# crypto-signal-lab

A research harness for crypto trading signals, built so that label leakage is hard to
commit and impossible to hide.

**[Open the live dashboard](https://crypto-signal-lab-beige.vercel.app)** to see the
results without installing anything. It runs on live Coinbase data for BTC, ETH and SOL,
and refreshes nightly once the daily bar closes.

It started with the lecture notes for Module 7, Lesson 4 of _Machine Learning in
Finance_, part of the MSc in Financial Engineering at WorldQuant University. The lesson
builds the familiar thing: a classifier that predicts Bitcoin's direction from technical
features, selected across nine model families and tuned by grid search, reporting
accuracy in the low nineties. As a tour of the pipeline it does its job well. Moving
averages, technical features, model selection, hyperparameter search, all of it in one
place. What it leaves open is why that accuracy figure is so high, and what you find if
you go looking.

This repository is what I found. It keeps the same construction, follows the number
back to its source, and builds out the tooling the question turns out to need:
forward-looking labels, purged cross-validation, cost-aware backtesting, and leakage
checks that run automatically. The conclusion is a good deal less flattering than 94%,
and considerably more useful.

> Research and educational software. Nothing here is financial advice, and no output
> is a recommendation to trade.

## If you took the same lesson

You will recognise this one. Module 7, Lesson 4. We trained a classifier to call Bitcoin's
direction, tuned it, and it came back somewhere in the nineties. Mine did too. I could not
leave it alone, and this repository is where that went.

The short version: that accuracy is real arithmetic and no forecasting whatsoever. The
target is `SMA10 > SMA60` measured at time _t_, and the feature matrix contains those same
moving averages, so the sign of one column reproduces the label for 100.000% of rows. The
model is being asked to rediscover an inequality it was handed. A two-line pandas expression
scores 100% and needs no training at all.

Once that is fixed, three more things turn out to be inflating the number, and each one is
measured here in isolation rather than asserted:

- the shuffled train/test split, worth about 10 points of accuracy on its own
- reporting a hyperparameter search's own best score as performance, worth another 4
- a backtest that charges nothing to trade and fills at a price nobody could have traded at

Close all four and the honest answer is **50.1%**, with none of nine model families beating
buy-and-hold once costs are paid. Less exciting, and considerably more useful.

A few things you might find worth a look:

**The random forest we all settled on comes near the bottom.** Not because forests are bad,
but because the comparison that chose it ran on a leaked target where every family scored in
the nineties, so it was never measuring what it appeared to.

**The multi-layer perceptron nearly fooled me too.** It reported the best Sharpe in the
whole survey, until I noticed its optimiser was stopping because it ran out of iterations
rather than because it had converged. Letting it converge moved it from best to last.

**Log loss caught that before anything else did**, while accuracy still looked respectable.
That alone changed how I read a classification report.

If you want to run it, `make up` is the whole thing, or open
[the notebook](notebooks/01-leakage-audit.ipynb) and read it like a writeup. If you find
something I have got wrong, an issue with a failing test is the most welcome kind of
contribution there is: a new leakage detector catching a mistake the current three miss
would be better still. And if you took the same exercise somewhere else and got a different
answer, I would genuinely like to know why.

## Where the number comes from

The construction defines its target like this:

```python
signal = (close.rolling(10).mean() > close.rolling(60).mean()).astype(int)
```

and then hands the model a feature matrix that contains `close.rolling(10).mean()`
under a different name. Because the label at time _t_ is a deterministic function of a
feature measured at the same instant, the model reaches 94% by rediscovering an
inequality it was given. It forecasts nothing at all, since nothing about the target
lies in the future.

None of this is an obscure trap. The same construction turns up across textbooks,
tutorials and blog posts, and it is genuinely difficult to spot, because accuracy on a
contemporaneous label looks identical to accuracy on a forecast.

Three further problems tend to travel with it, and each one inflates the score on its
own. A shuffled `train_test_split` applied to autocorrelated rolling-window features is
worth roughly 10 points of accuracy by itself. Reporting a hyperparameter search's own
best score as a performance estimate is worth another 4, because the winner was chosen
for scoring well on exactly those folds. And a backtest that charges nothing to trade,
fills at a price nobody could have traded at, and compares itself to a dummy classifier
rather than to the asset will flatter almost anything.

`crypto-signal-lab` addresses all of them and puts a test around each one, measuring what
each is worth in isolation, so the mistakes become hard to repeat rather than merely
documented somewhere.

## What it does differently

| Concern      | The standard construction                  | Here                                                       |
| ------------ | ------------------------------------------ | ---------------------------------------------------------- |
| Target       | `SMA10 > SMA60` at time _t_                | forward return sign, or triple-barrier, at _t+h_           |
| Features     | price levels, unbounded                    | dimensionless: log ratios, z-scores, bounded oscillators   |
| Scaling      | `StandardScaler` on the full sample        | rolling windows only; nothing fitted outside a fold        |
| Splitting    | `train_test_split(shuffle=True)`           | purged walk-forward keyed on label end times               |
| Tuning       | searched once, best score reported         | nested, searched inside each fold on training data only    |
| Model choice | nine families, compared on a leaked target | the same nine, compared on an honest one                   |
| Execution    | signal and fill on the same close          | at least one bar of lag, enforced                          |
| Costs        | none                                       | fees and slippage required, with retail-realistic defaults |
| Equity       | `returns.cumsum()`                         | `(1 + returns).cumprod()`                                  |
| Benchmark    | a dummy classifier                         | buy-and-hold, plus the plain crossover rule                |
| Leakage      | spotted by eye, sometimes                  | three automated checks in CI                               |

## Start here

Three ways in, in increasing order of effort.

The **[live dashboard](https://crypto-signal-lab-beige.vercel.app)** needs nothing from
you. Pick a market and a strategy and read the numbers, including the deliberately broken
one, so you can see what leakage looks like from the outside.

`make up` brings the whole stack up locally, models and all, and is described under
[Run the whole thing](#run-the-whole-thing).

And the notebook below is the argument itself, which is the one worth your time if you
want to know why any of it is true.

[notebooks/01-leakage-audit.ipynb](notebooks/01-leakage-audit.ipynb) is the full
audit, executed with its outputs intact. It reproduces the 99.7%, shows exactly where
that figure comes from, isolates the shuffled-split and tuning problems separately, then
rebuilds the model honestly and compares nine families through one harness. Seven figures,
and every number below is computed in it.

## Results on real BTC

Daily BTC-USD candles from Coinbase, 1,825 bars covering 2021-08-12 to 2026-08-10,
five-fold purged walk-forward, 10 bps fee plus 5 bps slippage per side. These are the
notebook's numbers, because the notebook pins its end date and is therefore reproducible.
`make demo` runs the same comparison against whatever data exists today, so its figures
move as bars arrive.

| Strategy                             | Sharpe | CAGR  | Max DD | Trades | Accuracy | Log loss | Leak   |
| ------------------------------------ | ------ | ----- | ------ | ------ | -------- | -------- | ------ |
| buy_and_hold                         | 1.02   | 44.3% | −53.1% | 1      | n/a      | n/a      | n/a    |
| rf_leaky (the original construction) | 0.92   | 28.7% | −38.7% | 29     | 99.7%    | 0.14     | fails  |
| gbm                                  | 0.67   | 8.0%  | −14.8% | 527    | 52.4%    | 0.83     | passes |
| naive_bayes                          | 0.64   | 9.6%  | −21.1% | 286    | 52.3%    | 1.07     | passes |
| sma_crossover                        | 0.57   | 14.8% | −39.0% | 35     | 49.8%    | n/a      | passes |
| logistic                             | 0.56   | 3.3%  | −7.7%  | 415    | 50.3%    | 0.79     | passes |
| cart                                 | 0.52   | 5.0%  | −14.7% | 120    | 51.6%    | 0.82     | passes |
| lda                                  | 0.40   | 1.7%  | −7.0%  | 437    | 50.4%    | 0.78     | passes |
| rf_direction                         | 0.13   | 0.4%  | −6.2%  | 205    | 50.0%    | 0.70     | passes |
| adaboost                             | 0.06   | 0.1%  | −4.1%  | 204    | 49.7%    | 0.70     | passes |
| knn                                  | 0.06   | 0.1%  | −21.2% | 438    | 52.3%    | 0.74     | passes |
| mlp                                  | −0.07  | −6.9% | −53.1% | 585    | 52.7%    | 5.32     | passes |

An uninformative forecast scores `ln(2)`, about 0.693, on log loss. Four things to read out
of that table.

The leaky row and the buy-and-hold row belong together. A model that is 99.7% accurate
still returns less than buying Bitcoin and leaving it alone, because being 99.7% accurate
about today's moving-average state tells you nothing whatsoever about tomorrow's price.
Close the leak and accuracy drops to about 50%, which is the honest difficulty of the
problem.

Nothing beats buy-and-hold, now across nine model families rather than one. For daily
trend signals on BTC from 2021 to 2026 that is the correct answer, and it gets reported
rather than tuned away.

The random forest sits near the bottom, at 0.13 against buy-and-hold's 1.02. The original
selects it, and on an honest evaluation across the same nine families it lands in the
bottom third. Not because random forests are a poor choice in general, but because the
selection that picked it was made on a leaked target where every family would have scored
in the nineties, so it was not measuring what it appeared to.

The accuracy column and the log-loss column disagree, and log loss is the one to trust.
`mlp` has the second-highest accuracy in the table at 52.7% and the worst Sharpe of
anything here, with a log loss above 5 against a 0.693 baseline. It is not occasionally
wrong, it is confidently wrong, and accuracy cannot see the difference because it only
records which side of a threshold each forecast landed on.

That row is also a cautionary tale about fitting, described in
[the notebook](notebooks/01-leakage-audit.ipynb). An earlier version of this table had
`mlp` at the _top_ on 0.82 Sharpe and the best accuracy in the survey. That figure came
from an optimiser which stopped because it hit its iteration cap rather than because it
had converged, and it warned about that on every fold. Letting it converge moved it from
best to last. Log loss had already flagged it while accuracy still looked fine, which is
the whole argument for watching a proper scoring rule.

Tuning does not rescue any of this either. Grid search and Gaussian-process optimisation
both leave nested out-of-sample accuracy near 50%, and the tuned forest's log loss settles
at 0.70 against that same baseline.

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
[web/README.md](web/README.md) on the dashboard. The published site works differently from
the local stack, which [Deployment](#deployment) explains.

The dashboard keeps live and per-bar information visibly apart. Price and the
distance-to-crossover meter move with every tick, while the signal is stamped with the
bar it came from and does not track price at all. Blurring those two would imply the
model is reacting when it cannot be.

## Run the whole thing

```bash
git clone https://github.com/lucas015/crypto-signal-lab
cd crypto-signal-lab
make hosts     # once, adds csl.local and api.csl.local to /etc/hosts (asks for sudo)
make up        # builds and starts the stack
```

| What               | Where                          |
| ------------------ | ------------------------------ |
| Dashboard          | http://csl.local:3200          |
| API docs           | http://api.csl.local:3200/docs |
| No hosts entry yet | http://127.0.0.1:3200          |

Nothing else on your machine needs stopping to run this. The stack publishes exactly one
port, and if 3200 is taken you can move it without touching anything else:

```bash
CSL_PORT=3300 make up          # once
echo CSL_PORT=3300 >> .env     # or permanently
```

`make up` checks the port first and tells you what holds it, rather than letting Docker
fail with `port is already allocated`. `make check-ports` runs that check on its own.
Defaults are 3200 for the stack and 8889 for `make notebook`, both chosen because 8080 and
8888 are the two ports a developer machine is most likely to have spoken for already.

`make help` lists every target. The ones you will actually use:

```bash
make test        # core's 100 tests, api's 60, plus web typecheck and lint, in containers
make logs        # tail the stack
make demo        # print the comparison table from inside the container
make notebook    # JupyterLab with csl installed, on :8889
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

## Deployment

The site is live at
[crypto-signal-lab-beige.vercel.app](https://crypto-signal-lab-beige.vercel.app),
deployed from `development` by the publish workflow. The rest of this section is how that
works, and how to point it at your own Vercel project.

The service and the published site are two different things, and the difference is worth
understanding before you clone this.

**Locally** you run the whole stack: `make up` gives you FastAPI holding a live exchange
socket, fitting models on demand, with the fee and fold controls fully interactive. That
is the development and research setup.

**Published** there is no server at all. The Python runs once a day as a scheduled job,
writes its results to static JSON, and a static site reads them. Nothing listens for
requests, nothing needs a credit card, and nothing can fall over at three in the morning.

```text
    00:05 UTC, once a day
GitHub Actions ──► fits the models ──► writes JSON into the repo
                                            │
                                            ▼
                          Vercel redeploys automatically on that commit
                                            │
                                            ▼
browser ──► static site on Vercel ──► reads the JSON
       └──► wss://ws-feed.exchange.coinbase.com   (live price, no backend involved)
```

Three things make that work.

**A daily job is the correct cadence, not a compromise.** The models run on daily bars, so
exactly one signal exists per day and it becomes knowable at 00:00 UTC. A job that runs
after each close does everything a permanently-running server would, because there is
nothing new to compute in between.

**The browser can reach the exchange itself.** Coinbase's public feed needs no API key and
accepts browser origins, so live price arrives without anything of ours in the middle. The
only reason the local API holds that socket is to share one upstream connection across
clients.

**The one live indicator is cheap to recompute client-side.** The distance to the crossover
is `(SMA10 - SMA60) / SMA60` over closes, which is a few lines of TypeScript against the
closes already in the static JSON. The other twenty-one features are not needed to render
anything.

What the published version gives up: the fee and fold controls become a fixed set of
precomputed scenarios rather than free-form inputs, because nothing can fit a model on
demand. Everything else survives, including all nine model families, the backtests, the
leakage diagnostics and the live price.

### Why not host the API

Serverless platforms are the wrong shape for it, on three counts. It holds a persistent
WebSocket, and a function that answers one request cannot. Its result cache lives in
process memory, which is not shared between invocations, so every request would become a
cold multi-second fit. And its warm-up task assumes a long-lived process.

Platforms that do offer long-running containers generally want a card on file, or they
scale to zero and lose both the socket and the cache on every idle period. `api/Dockerfile`
is ready for one when it is worth paying for, and `INSTALL_DEV=false` builds a lean image
without the test tooling.

### Building the data

```bash
make export         # a few minutes: three products, eleven strategies, ten scenarios
make export-quick   # one product, one scenario, for a smoke test
```

That writes `web/public/data`, roughly 5 MB. It is gitignored on purpose: the workflow
regenerates it from scratch every night, so committing it daily would add about 2 GB of
history a year for files nobody needs to keep.

To see the published shape locally, leave the API base empty:

```bash
cd web && NEXT_PUBLIC_API_BASE= npm run dev
```

### Setting it up on Vercel

Once, in the Vercel dashboard:

1. **Add New Project**, then import this repository. Vercel works with private repositories
   on the free plan, so the repo does not have to be public.
2. Set **Root Directory** to `web`. This is the step people miss, and without it the build
   fails because the repository root has no `package.json`. Note that the workflow's deploy
   step then runs from the repository _root_ rather than from `web`, because `vercel build`
   applies this setting itself and doing both gives an ENOENT naming a doubled `web/web`
   path.
3. Leave the framework as the detected Next.js, and leave the build and output settings
   alone.
4. Leave `NEXT_PUBLIC_API_BASE` **unset**. Empty means "read the static JSON". Set it only
   if you have a live API somewhere and want the site to talk to it instead.
5. Leave `NEXT_OUTPUT` **unset** too. Vercel needs Next's default output mode; the Docker
   image sets it to `standalone` for its own purposes. Forcing standalone on Vercel fails
   with `ENOENT ... next-server.js.nft.json`, which points at a missing file rather than
   the setting responsible. See [web/README.md](web/README.md) for the full table.
6. **Turn off Vercel's git integration** for this project, under Settings then Git. The
   nightly workflow builds the data and deploys the finished output itself, so a
   git-triggered build would deploy a site with no data in it and overwrite a good
   deployment with a broken one.

Then add three secrets:

| Secret              | Where to find it                                                                        |
| ------------------- | --------------------------------------------------------------------------------------- |
| `VERCEL_TOKEN`      | Vercel account settings, Tokens, create one. Scope it to the team that owns the project |
| `VERCEL_ORG_ID`     | Vercel project settings, General, or `.vercel/project.json` after `vercel link`         |
| `VERCEL_PROJECT_ID` | the same place                                                                          |

Only the token is a credential. The two IDs are addresses and are not sensitive.

There are two places these can live, and the difference is easy to lose an afternoon to.
**Repository secrets**, under Settings then Secrets and variables then Actions, are visible
to every job. **Environment secrets**, under Settings then Environments, are visible only to
a job that names that environment. This workflow declares `environment: Production`, so
either works: put them in an environment called `Production`, spelled exactly that way
since the name is case-sensitive, or as repository secrets and delete that line from the
workflow.

If the names do not line up, every secret resolves to an empty string and the deploy step
stops with a message naming which ones it could not see. It cannot tell you they exist but
are out of scope, because from inside the job there is genuinely no difference between a
secret that is absent and one it is not allowed to read.

With those in place, [`.github/workflows/publish.yml`](.github/workflows/publish.yml)
deploys on three triggers.

| Trigger               | When                                                 | Cost                           |
| --------------------- | ---------------------------------------------------- | ------------------------------ |
| Push to `development` | touching `web/`, `core/` or the workflow itself      | usually a couple of minutes    |
| Schedule              | 00:20 UTC daily, twenty minutes after the bar closes | ten to fifteen minutes         |
| Manual                | Actions, publish, Run workflow                       | either, depending on the cache |

The push trigger is what Vercel's git integration used to do, and it has to live here now
because the site cannot be built from source alone: the data has to be computed first. A
README edit does not trigger a deployment, since the paths are filtered.

Most pushes do not need the models refitted, so the precomputed data is cached against the
date and a hash of `core/src` and the exporter. A push that only touches the web layer
restores that cache and skips straight to building, which is why it is minutes rather than
a quarter of an hour. The nightly run always misses the cache, because the date has moved
on and a new bar has closed.

The output is validated either way. Every file has to parse strictly and contain no `NaN`
before the build runs, because a malformed file would otherwise show up as a silently empty
panel in the browser.

### Costs

|                      |                                                                          |                            |
| -------------------- | ------------------------------------------------------------------------ | -------------------------- |
| GitHub Actions       | 2,000 minutes a month on a private repository, unlimited on a public one | a daily job uses about 150 |
| Vercel Hobby         | static hosting, private repositories included                            | free                       |
| Coinbase market data | public endpoints, no API key                                             | free                       |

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

Tuning is nested, so the search runs inside each fold rather than once across everything:

```python
from csl.tuning import BayesSearch, GridSearch

tuned = walk_forward(
    RandomForestDirection(),
    bars,
    n_splits=5,
    search=GridSearch({"max_depth": [2, 3, 4, 6, 10], "min_samples_leaf": [5, 20, 60]}),
)
print(tuned.oos_accuracy)        # honest, because the search never saw these folds
print(tuned.chosen_params())     # what each fold picked, and how stable that was
```

Cost scales as folds times candidates times inner folds, so the call above is 450 fits and
takes a couple of minutes. That is the price of a tuning score that is not inflated by its
own selection. `BayesSearch` takes continuous bounds instead of a grid and gets there in
fewer evaluations.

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

| Module            | Responsibility                                                           |
| ----------------- | ------------------------------------------------------------------------ |
| `csl.features`    | causal, scale-free indicators, via `build_features`                      |
| `csl.labels`      | forward-looking targets carrying `t_end`, the time each outcome is known |
| `csl.cv`          | `PurgedWalkForward` and `PurgedKFold`, purging and embargoing on `t_end` |
| `csl.backtest`    | vectorised backtester that knows about costs and execution lag           |
| `csl.metrics`     | Sharpe, Sortino, Calmar, drawdown, turnover                              |
| `csl.diagnostics` | `future_perturbation_test`, `truncation_test`, `leakage_report`          |
| `csl.tuning`      | `GridSearch` and `BayesSearch`, scored on purged inner folds             |
| `csl.evaluate`    | `walk_forward` and `compare_strategies`, the only scoring path           |
| `csl.strategies`  | plugin registry and built-ins                                            |
| `csl.data`        | Coinbase candles, Parquet cache, synthetic bars                          |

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

`future_perturbation_test` rewrites every bar after _t_, rebuilds, and asserts that the
features at _t_ did not move. It catches `shift(-1)`, centred windows and `bfill`.

`truncation_test` recomputes on history truncated at _t_ and asserts that row _t_ is
unchanged. This is the check that catches full-sample scalers and expanding statistics,
and the property it enforces matters in production too: the value your model sees today
has to equal the value your backtest sees for the same bar a year from now.

`leakage_report` works on an assembled `(X, y, t_end)`. It flags a label that resolves
no later than the features predicting it, and any single feature that can reproduce the
label under a depth-3 tree.

The first two run against every registered strategy in the shared test suite, so a
contributed strategy that leaks will fail CI without anyone reviewing it by hand.

## Contributing

`development` is protected, so changes arrive by pull request: branch, push, open a PR, and
CI plus a review gate it. Merging is also what deploys, since the publish workflow fires on
a push to that branch. See [CONTRIBUTING.md](CONTRIBUTING.md) for the detail.

Adding a strategy is the main way in:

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

The starting point was the lecture notes for Module 7, Lesson 4 of _Machine Learning
in Finance_, part of the MSc in Financial Engineering at WorldQuant University. That is
an attribution and nothing more. None of the course material is reproduced here, not the
notes, not the notebooks, not the data, and none of it is redistributed in any form. It
stays where it belongs, with the people who wrote it.

What is here is an independent implementation written from scratch, extending the topic
in the direction the lesson raises without pursuing: where the accuracy comes from, how
to detect it mechanically, and what the honest result looks like once it has been
removed. If you want the lesson itself, you will need to be enrolled, which is as it
should be.

The techniques involved are long established and publicly documented, including
moving-average crossovers, RSI, random forests, Bayesian hyperparameter optimisation,
purged cross-validation and triple-barrier labelling. The primary sources are below.

- Marcos López de Prado, _Advances in Financial Machine Learning_, Wiley 2018, on
  purging, embargo and triple-barrier labelling.
- Snoek, Larochelle and Adams, "Practical Bayesian Optimization of Machine Learning
  Algorithms", _NeurIPS_ 25, 2012.
- Bergstra, Bardenet, Bengio and Kégl, "Algorithms for Hyper-parameter Optimization",
  _NeurIPS_ 24, 2011.

## Data and attribution

Market data comes from the [Coinbase Exchange public API](https://docs.cdp.coinbase.com/exchange/docs/welcome),
which serves candles and a trade feed without needing an API key. Thanks to Coinbase for
publishing it openly, since a project like this is only possible because that data is
freely reachable.

Prices belong to Coinbase. Nothing is redistributed here: candles are fetched at runtime
and cached under `core/data/cache/`, which is gitignored deliberately. The dashboard names
the venue, the bar count and the date range in its own panel, served from
`/api/datasource`, because the same pair prices differently across venues and a result is
underspecified without saying where it came from.

`yfinance` was the obvious alternative and was rejected. It scrapes an undocumented
endpoint, rate-limits aggressively, and returns adjusted series that change retroactively,
which is fine for a notebook and unusable behind a service.

## Security notes

Nothing here handles money, holds credentials, or accepts user input beyond a product name
checked against an allow-list. A few things are still worth stating plainly, since you may
run this on your own machine.

**Both published ports bind to loopback.** Docker publishes on every interface by default,
and `make notebook` starts JupyterLab with authentication disabled. On any other interface
that would hand arbitrary code execution to everyone sharing your network. Tokenless is
acceptable only because nothing off-host can reach it. If you change `CSL_BIND`, put
authentication back first.

**The API allow-lists products.** Without that, any caller could make the service fetch
arbitrary symbols from the exchange on demand. It also caps concurrent model fits, because
a fit is CPU-bound and a burst of cold requests would otherwise take the whole machine.

**Workflow tokens are read-only.** Neither workflow needs to write to the repository, since
the precomputed data is deliberately not committed. Deployment authenticates with the Vercel
token instead. Nothing runs on `pull_request_target`, so a pull request from a fork can run
the tests but cannot reach any secret.

**The only real credential is `VERCEL_TOKEN`.** The two Vercel IDs are addresses, not
secrets. If the token leaks, revoke it in Vercel and create another; nothing else needs
rotating.

## Licence

MIT. Market data fetched at runtime belongs to the exchange that served it and is not
redistributed here, which is why `data/cache/` is gitignored on purpose.
