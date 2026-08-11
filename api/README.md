# api — FastAPI service over `csl`

A thin layer. The API computes nothing a notebook could not: it fits strategies
through `csl.evaluate.walk_forward`, backtests through `csl.backtest.run_backtest`,
and serves the results. There is no second implementation of a feature, a label, or a
cost model here — if the API and the research disagree about a number, that is a bug
in this layer.

See the [project README](../README.md) for what the research actually found.

## Run it

Simplest is `make up` from the repo root — this runs behind nginx alongside the
dashboard, reachable at http://api.csl.local:8080/docs. `make api-logs` tails it,
`make api-bash` shells in, `make test-api` runs the suite in the container.

Natively:

```bash
cd api
python -m venv .venv && source .venv/bin/activate
pip install -e "../core[data]"     # the sibling core package, first
pip install -e ".[dev]"

csl-api --reload                   # http://127.0.0.1:8000/docs
pytest -q
```

`core` is not on PyPI, so it cannot be a declared dependency — install it first.
`cslapi/__init__.py` fails with that instruction if you forget.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness, versions, feed status |
| GET | `/api/products` | the product allow-list |
| GET | `/api/strategies` | registry, with `leaks_by_design` flags |
| GET | `/api/features` | feature dictionary, from `FEATURE_SPEC` |
| GET | `/api/candles` | OHLCV bars for charting |
| GET | `/api/signal` | current target position + the bar it came from |
| GET | `/api/backtest` | purged walk-forward, folds, equity curve, leakage |
| GET | `/api/compare` | several strategies + a buy-and-hold row |
| GET | `/api/diagnostics` | the leakage report on its own |
| WS | `/ws/stream` | live price + indicators recomputed on the in-progress bar |

Interactive docs at `/docs`; the OpenAPI schema at `/openapi.json` is what the
Next.js client should be typed from.

```bash
curl 'localhost:8000/api/signal?strategy=rf_direction' | jq
curl 'localhost:8000/api/compare?strategies=rf_direction,sma_crossover,rf_leaky_demo' | jq '.rows'
curl 'localhost:8000/api/diagnostics?strategy=rf_leaky_demo' | jq   # fails on purpose
```

## Three things that shaped the design

**Fitting is too slow for a request.** A walk-forward over five years of daily bars
takes seconds. Results are cached on a TTL, keyed by every parameter that affects
them — including the cost model, so two fee assumptions can never collide and serve
each other's numbers. The cache is *single-flight*: a front end opening three charts
at once fires three identical cold requests, and per-key locking means one fit
happens instead of three.

**Fitting is CPU-bound.** scikit-learn holds the GIL for long stretches, so a fit on
the event loop stalls every other connection including the WebSocket. All heavy work
goes through `asyncio.to_thread`, capped by a semaphore so a burst of cold-cache
requests cannot take the whole machine.

**`NaN` is not JSON.** Sharpe is undefined for a constant return series and ROC-AUC
for a single-class fold. `float('nan')` serialises to a bare `NaN` token that
`JSON.parse` rejects outright, so every float crossing the boundary is sanitised to
`null` — which also says something truer than `0` would. A test reparses each
endpoint's raw body strictly to prove it.

## What "live" honestly means

The models run on **bars**. A daily strategy emits one signal per day, and streaming
cannot change that. So the WebSocket does not pretend to stream signals. It streams:

- **price**, throttled to once a second, and
- **indicators recomputed against the in-progress bar** — `sma_gap_10_60`, `rsi_14`
  and friends — so a UI can show the market approaching or retreating from a
  crossover continuously.

Every message repeats the current signal stamped with `signal_as_of`, the bar it came
from. It deliberately does not move between bars. That stamp is the difference
between a live dashboard and a misleading one, and the same applies to
`/api/signal`: read `as_of` and `bar_age_hours` before acting on `position`.

One upstream Coinbase connection is shared by all clients. Client queues are bounded
and drop-oldest — a slow browser cannot grow server memory, and for a price ticker
only the newest value has any worth.

## Configuration

Every setting is overridable with a `CSL_`-prefixed environment variable, or a
`.env` file.

| Variable | Default | Notes |
| --- | --- | --- |
| `CSL_DEFAULT_PRODUCT` | `BTC-USD` | |
| `CSL_ALLOWED_PRODUCTS` | `["BTC-USD","ETH-USD","SOL-USD"]` | allow-list; without it any caller could make the service fetch arbitrary symbols |
| `CSL_RESULT_TTL_SECONDS` | `3600` | daily bars cannot change faster |
| `CSL_MAX_CONCURRENT_FITS` | `2` | caps CPU under a cold-cache burst |
| `CSL_ENABLE_LIVE_FEED` | `true` | set `false` for a REST-only deployment |
| `CSL_STREAM_THROTTLE_SECONDS` | `1.0` | |
| `CSL_CORS_ORIGINS` | `["http://localhost:3000"]` | the Next.js dev server |
| `CSL_USE_SYNTHETIC_DATA` | `false` | offline mode; what the tests use |

## Tests

Fully offline. `CSL_USE_SYNTHETIC_DATA` swaps the Coinbase source for
`csl.synthetic_ohlcv`, and the live feed is disabled — the feed's parsing, throttling
and fan-out are tested by driving `LiveFeed._handle` with captured Coinbase payloads
instead of opening a socket. CI never depends on an exchange being reachable.
