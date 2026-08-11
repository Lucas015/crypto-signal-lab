# web — single-page dashboard

Next.js App Router + TypeScript. One page, no chart library, no state library.

See the [project README](../README.md) for what the research found, and
[api/README.md](../api/README.md) for the endpoints this consumes.

## Run it

Simplest is `make up` from the repo root: nginx serves this and the API on one
origin at http://csl.local:8080, so no CORS and no env var.

Natively, the API must be running first — the browser talks to it directly.

```bash
cd api && csl-api                      # terminal 1, http://127.0.0.1:8000
cd web && npm install && npm run dev   # terminal 2, http://localhost:3000
```

```bash
npm run typecheck   # tsc --noEmit
npm run lint        # eslint
npm run build       # production build
```

Configuration is one variable, in `.env.local`:

```text
NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000
```

**Leave it unset behind the proxy.** Empty means same-origin, so the app fetches
`/api` and `/ws` relative to wherever it was loaded — which needs no CORS grant and
bakes no hostname into the bundle. It is only set for the native loop, where the API
is a separate process on another port. `NEXT_PUBLIC_*` is inlined at build time, so
this is a build-time decision: `web/Dockerfile` sets it empty deliberately.

## What the page shows

| Panel | Source | Updates |
| --- | --- | --- |
| Live price, 24h change | `/ws/stream` | every tick (~1/s) |
| Distance to crossover | `/ws/stream` indicators | every tick |
| Signal — position, direction, P(up) | `/api/signal` | once per bar |
| Out-of-sample equity vs buy-and-hold | `/api/backtest` | on control change |
| Strategy comparison | `/api/compare` | on control change |
| Leakage diagnostics | `/api/backtest` | on control change |

## The one thing this UI must not do

**Never animate the signal.** The models run on bars, so a daily strategy's position
is a statement about the last *completed* bar and cannot change until the next one
closes — no matter how far the price moves in between.

So the page separates the two explicitly. Live price and the crossover meter move
continuously and say so. The signal card is stamped `As of 10 Aug 2026 · 43 hours ago`
with a note that it does not track the live price. Removing that distinction would
turn a research dashboard into a misleading one, which is the failure this whole
project exists to avoid.

The same reasoning drives two smaller choices: `leaks_by_design` strategies get a
warning banner rather than being hidden, and the comparison table always carries the
buy-and-hold row.

## Design notes

**Palette.** Categorical hues are assigned in fixed slot order and never cycled. The
three-slot set was validated for colourblind separation against both surfaces (worst
all-pairs deutan ΔE 9.2 light / 9.4 dark). Tritan separation between the aqua and
orange slots is narrow, so every series is direct-labelled — identity never rests on
hue alone. Buy-and-hold is drawn as dashed grey chrome, not a fourth series, because
it is the baseline the others are read against.

Colour follows strategy *identity*, not rank, so re-sorting the table never repaints
the rows.

**Dark mode** is a selected set of steps for the dark surface, not an inverted light
palette. The full light palette is defined on bare `:root` so no colour has its only
definition inside a media query; dark overrides the same tokens under both
`prefers-color-scheme` and `[data-theme]`.

**Charts are hand-rolled SVG** ([`LineChart.tsx`](src/components/LineChart.tsx)) —
about 250 lines, versus a ~100KB dependency, and it renders in real pixels via
`ResizeObserver` rather than a scaled `viewBox` so stroke weights stay at their
specified weight at every screen size. One y-axis, always: two measures of different
scale get two charts, never a second axis.

**Nulls are rendered as em dashes.** The API sends `null` for genuinely undefined
statistics — Sharpe on a constant return series, ROC-AUC on a single-class fold — and
every formatter in [`format.ts`](src/lib/format.ts) shows `—` rather than inventing a
`0.00`.

**Types** in [`types.ts`](src/lib/types.ts) mirror `api/src/cslapi/schemas.py` by
hand. The API publishes an OpenAPI schema, so they can be generated instead if they
start to drift:

```bash
npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/lib/api-schema.ts
```

**Stale-while-revalidate.** `useAsync` keys each request on a string and stores the
key alongside the settled result, so `loading` and `refreshing` are derived rather
than set synchronously in an effect. Two consequences: nudging a fee by 1 bp leaves
the previous chart on screen instead of collapsing to a spinner, and a slow cold
backtest cannot overwrite a newer response — which would otherwise leave the page
showing numbers that do not match its own controls.
