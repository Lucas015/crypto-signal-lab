# api, the FastAPI service over `csl`

A thin layer, and deliberately so. The API computes nothing a notebook could not: it
fits strategies through `csl.evaluate.walk_forward`, backtests through
`csl.backtest.run_backtest`, and serves the results. There is no second implementation
of a feature, a label or a cost model anywhere in here, so if the API and the research
ever disagree about a number, the bug is in this layer.

The [project README](../README.md) covers what the research actually found.

## Run it

Easiest is `make up` from the repository root, which starts this behind nginx alongside
the dashboard and makes it reachable at <http://api.csl.local:3200/docs>. From there
`make api-logs` tails it, `make api-bash` shells in, and `make test-api` runs the suite
inside the container.

Natively:

```bash
cd api
python -m venv .venv && source .venv/bin/activate
pip install -e "../core[data]"     # the sibling core package goes first
pip install -e ".[dev]"

csl-api --reload                   # http://127.0.0.1:8000/docs
pytest -q
```

Because `core` is not published to PyPI it cannot be a declared dependency, so it has
to be installed first. If you forget, `cslapi/__init__.py` fails with those exact
instructions rather than a confusing traceback.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness, versions, feed status |
| GET | `/api/products` | the product allow-list |
| GET | `/api/datasource` | which venue the data came from, bar count and range |
| GET | `/api/strategies` | registry, with `leaks_by_design` flags |
| GET | `/api/features` | feature dictionary, straight from `FEATURE_SPEC` |
| GET | `/api/candles` | OHLCV bars for charting |
| GET | `/api/signal` | current target position, and the bar it came from |
| GET | `/api/backtest` | purged walk-forward, folds, equity curve, leakage |
| GET | `/api/compare` | several strategies plus a buy-and-hold row |
| GET | `/api/diagnostics` | the leakage report on its own |
| WS | `/ws/stream` | live price, plus indicators recomputed on the in-progress bar |

Interactive docs live at `/docs`, and the OpenAPI schema at `/openapi.json` is what the
Next.js client should be typed from.

```bash
curl 'localhost:8000/api/signal?strategy=rf_direction' | jq
curl 'localhost:8000/api/compare?strategies=rf_direction,sma_crossover,rf_leaky_demo' | jq '.rows'
curl 'localhost:8000/api/diagnostics?strategy=rf_leaky_demo' | jq   # fails on purpose
```

## Three things that shaped the design

**Fitting is far too slow for a request path.** A walk-forward over five years of daily
bars takes seconds, so results are cached on a TTL keyed by every parameter that
affects them, the cost model included. Two fee assumptions can therefore never collide
and serve each other's numbers, and there is a test for exactly that. The cache is also
single-flight: a front end opening three charts at once fires three identical cold
requests, and per-key locking turns that into one fit instead of three.

**Fitting is CPU-bound.** scikit-learn holds the GIL for long stretches, so a fit on the
event loop would stall every other connection, WebSocket included. All heavy work goes
through `asyncio.to_thread` behind a semaphore, which also stops a burst of cold-cache
requests taking the whole machine.

**`NaN` is not JSON.** Sharpe is undefined for a constant return series and ROC-AUC for
a single-class fold, and `float('nan')` serialises to a bare `NaN` token that
`JSON.parse` rejects outright. Every float crossing the boundary is sanitised to `null`,
which also happens to say something truer than `0` would. One test reparses each
endpoint's raw body strictly to prove it.

## Provenance is served, not assumed

`/api/datasource` names the venue, the product, the bar count and the date range. Two
reasons it is an endpoint rather than a constant in the dashboard. The same pair prices
differently across venues, so a result is underspecified without naming the source it was
computed from. And when `CSL_USE_SYNTHETIC_DATA` is on, `is_synthetic` lets the UI put a
banner up: a dashboard presenting generated bars as though they were Bitcoin is worse
than one showing nothing at all.

## Why tuning is not an endpoint

`csl.tuning` is deliberately absent from the HTTP surface. A nested search costs folds
times candidates times inner folds, so a five-fold walk-forward over a 30-point grid is
450 model fits and a couple of minutes of CPU. Caching does not help, because the first
caller still waits, and a handful of concurrent cold requests would saturate the machine
behind the fit semaphore while the WebSocket starves.

Tuning belongs in the notebook or a scheduled job that writes its result somewhere the
service can read. Exposing it as a request would give the front end a button that looks
like the others and behaves nothing like them.

## What "live" honestly means

The models run on bars. A daily strategy emits one signal per day and no amount of
streaming will change that, so the WebSocket does not pretend to stream signals. What
it streams is price, throttled to roughly once a second, and indicators recomputed
against the in-progress bar, `sma_gap_10_60` and `rsi_14` among them, so a UI can show
the market approaching or retreating from a crossover continuously.

The signal is sent once per connection, in the snapshot, stamped with `signal_as_of`.
It deliberately does not move between bars. Ticks carry only market-wide data, since a
tick fans out to every subscriber of a product regardless of which strategy they asked
for, and a per-strategy value on that stream would reach clients it does not belong to.
The same reading applies to `/api/signal`: check `as_of` and `bar_age_hours` before
acting on `position`.

One upstream Coinbase connection is shared by all clients. Client queues are bounded
and drop oldest, so a slow browser cannot grow server memory, and for a price ticker
only the newest value has any worth anyway.

## Configuration

Every setting is overridable with a `CSL_`-prefixed environment variable, or a `.env`
file.

| Variable | Default | Notes |
| --- | --- | --- |
| `CSL_DEFAULT_PRODUCT` | `BTC-USD` | |
| `CSL_ALLOWED_PRODUCTS` | `["BTC-USD","ETH-USD","SOL-USD"]` | an allow-list, because without one any caller could make the service fetch arbitrary symbols |
| `CSL_RESULT_TTL_SECONDS` | `3600` | daily bars cannot change faster than this |
| `CSL_MAX_CONCURRENT_FITS` | `2` | caps CPU under a cold-cache burst |
| `CSL_ENABLE_LIVE_FEED` | `true` | set `false` for a REST-only deployment |
| `CSL_STREAM_THROTTLE_SECONDS` | `1.0` | |
| `CSL_CORS_ORIGINS` | `["http://localhost:3000"]` | only needed when the dashboard is on another origin |
| `CSL_USE_SYNTHETIC_DATA` | `false` | offline mode, which is what the tests use |

## Tests

The suite is fully offline. `CSL_USE_SYNTHETIC_DATA` swaps the Coinbase source for
`csl.synthetic_ohlcv` and the live feed is switched off, so the feed's parsing,
throttling and fan-out get tested by driving `LiveFeed._handle` with captured Coinbase
payloads rather than opening a socket. CI never depends on an exchange being reachable.
