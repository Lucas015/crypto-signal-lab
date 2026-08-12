# web, the single-page dashboard

Next.js App Router with TypeScript. One page, no chart library, no state library.

See the [project README](../README.md) for what the research found, and
[api/README.md](../api/README.md) for the endpoints this consumes.

## Run it

Easiest is `make up` from the repository root. nginx then serves this and the API on a
single origin at <http://csl.local:3200>, which means no CORS and no environment
variable to set.

Natively the API has to be running first, since the browser talks to it directly.

```bash
cd api && csl-api                      # terminal 1, http://127.0.0.1:8000
cd web && npm install && npm run dev   # terminal 2, http://localhost:3000
```

```bash
npm run typecheck   # tsc --noEmit
npm run lint        # eslint
npm run build       # production build
```

Configuration comes down to one variable in `.env.local`:

```text
NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000
```

Leave it unset behind the proxy. Empty means same-origin, so the app fetches `/api` and
`/ws` relative to wherever it was loaded, which needs no CORS grant and bakes no
hostname into the bundle. It only gets set for the native loop, where the API is a
separate process on another port. Since `NEXT_PUBLIC_*` values are inlined at build
time this is a build-time decision, and `web/Dockerfile` sets it empty on purpose.

## Build modes

One variable, `NEXT_OUTPUT`, picks the output layout, because three consumers want three
different ones.

| `NEXT_OUTPUT` | Produces | Used by |
| --- | --- | --- |
| unset | Next's default `.next` | **Vercel** |
| `standalone` | `.next/standalone`, a self-contained server | `web/Dockerfile` |
| `export` | `out/`, static files | the published no-backend site |

Leave it unset on Vercel. Vercel runs its own output tracing after the build, and
`standalone` writes a different layout, so forcing it makes the deployment fail with

```text
ENOENT: no such file or directory, open '.next/next-server.js.nft.json'
```

which names a missing file rather than the setting that caused it. That is why the mode is
an environment variable rather than a constant in `next.config.ts`.

## What the page shows

| Panel | Source | Updates |
| --- | --- | --- |
| Live price, 24h change | `/ws/stream` | every tick, roughly once a second |
| Distance to crossover | `/ws/stream` indicators | every tick |
| Signal: position, direction, P(up) | `/api/signal` | once per bar |
| Out-of-sample equity against buy-and-hold | `/api/backtest` | when a control changes |
| Strategy comparison | `/api/compare` | when a control changes |
| Leakage diagnostics | `/api/backtest` | when a control changes |
| Data provenance and attribution | `/api/datasource` | when the market changes |

## The one thing this UI must not do

Never animate the signal. The models run on bars, so a daily strategy's position is a
statement about the last completed bar and cannot change until the next one closes, no
matter how far the price moves in between.

The page therefore separates the two explicitly. Live price and the crossover meter
move continuously and say as much. The signal card is stamped `As of 10 Aug 2026, 43
hours ago` alongside a note that it does not track the live price. Take that
distinction away and a research dashboard turns into a misleading one, which is the
exact failure this project exists to avoid.

The same reasoning drives three smaller choices. Strategies flagged `leaks_by_design` get
a warning banner rather than being hidden. The comparison table always carries the
buy-and-hold row. And when the API reports `is_synthetic`, a banner goes above everything
else, because generated bars change how every number on the page should be read.

Provenance sits in its own panel near the foot: venue, bar count, date range and the
attribution text, all served from `/api/datasource` rather than hardcoded here, so the
panel cannot describe a source the service is not actually using.

## Design notes

**Palette.** Categorical hues are assigned in fixed slot order and never cycled. The
three-slot set was validated for colourblind separation against both surfaces, with a
worst all-pairs deutan ΔE of 9.2 in light mode and 9.4 in dark. Tritan separation
between the aqua and orange slots is narrow, so every series carries a direct label and
identity never rests on hue alone. Buy-and-hold is drawn as dashed grey chrome rather
than a fourth series, because it is the baseline the others are read against.

Colour follows strategy identity rather than rank, so re-sorting the table never
repaints the rows.

**Dark mode** is a selected set of steps chosen for the dark surface, not an inverted
light palette. The full light palette is defined on bare `:root` so that no colour has
its only definition inside a media query, and dark then overrides the same tokens under
both `prefers-color-scheme` and `[data-theme]`.

**Charts are hand-rolled SVG.** [`LineChart.tsx`](src/components/LineChart.tsx) runs to
about 250 lines against a dependency of roughly 100KB, and it renders in real pixels via
`ResizeObserver` rather than a scaled `viewBox`, so stroke weights hold at their
specified weight on every screen size. One y-axis, always: two measures of different
scale get two charts rather than a second axis.

**Nulls render as em dashes.** The API sends `null` for statistics that are genuinely
undefined, Sharpe on a constant return series or ROC-AUC on a single-class fold, and
every formatter in [`format.ts`](src/lib/format.ts) shows a dash instead of inventing a
`0.00`.

**Types** in [`types.ts`](src/lib/types.ts) mirror `api/src/cslapi/schemas.py` by hand.
The API publishes an OpenAPI schema, so they can be generated instead if they ever start
to drift:

```bash
npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/lib/api-schema.ts
```

**Stale-while-revalidate.** `useAsync` keys each request on a string and stores that key
alongside the settled result, so `loading` and `refreshing` are derived rather than set
synchronously inside an effect. Two things follow. Nudging a fee by 1 bp leaves the
previous chart on screen instead of collapsing to a spinner, and a slow cold backtest
cannot overwrite a newer response, which would otherwise leave the page showing numbers
that contradict its own controls.
