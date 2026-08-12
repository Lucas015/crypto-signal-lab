/**
 * Where the dashboard's data comes from.
 *
 * Two modes, one interface. `NEXT_PUBLIC_API_BASE` decides which:
 *
 * **api** — a live FastAPI service, which fits models on request. This is `make up`
 * locally, and the mode to use if you ever host the service.
 *
 * **static** — precomputed JSON under `/data`, written by
 * `core/scripts/export_static.py` and refreshed by a scheduled job. No backend exists.
 * This is what the published site uses.
 *
 * Both return identical shapes, because the exporter deliberately emits the same
 * payloads the API does. Every panel is therefore written once, against one interface,
 * and cannot behave differently depending on how the site was deployed.
 *
 * The live price is not in here. It comes straight from the exchange in both modes,
 * which is why the published site has a moving price with nothing of ours in the
 * middle. See `useCoinbase`.
 */

"use client";

import { API_BASE } from "./api";
import type { CostScenario } from "./scenarios";
import type {
  BacktestResponse,
  CandleSeries,
  ComparisonResponse,
  DataSourceInfo,
  EquityPoint,
  Manifest,
  SignalResponse,
  StrategyInfo,
} from "./types";

export type Mode = "api" | "static";

/** How the static exporter writes an equity curve: parallel arrays, dates, 5 s.f. */
interface CompactEquity {
  t: string[];
  eq: number[];
  bench: number[];
}

type CompactBacktest = Omit<BacktestResponse, "equity"> & { equity: CompactEquity };

/** Back to the shape the chart and the API both use. */
function expandEquity(compact: CompactEquity): EquityPoint[] {
  return compact.t.map((date, i) => ({
    // Dates only in the file, since these are daily bars and the time is always
    // midnight UTC. Stated explicitly rather than left to the parser's local-time guess.
    timestamp: `${date}T00:00:00Z`,
    equity: compact.eq[i] ?? 0,
    benchmark_equity: compact.bench[i] ?? 0,
    // Neither is charted. They exist on the type because the live API still sends them.
    drawdown: 0,
    position: 0,
  }));
}

/** Resolved at build time, since `NEXT_PUBLIC_*` values are inlined then. */
export const MODE: Mode = API_BASE ? "api" : "static";

const DATA = "/data";

async function getJson<T>(url: string, what: string): Promise<T> {
  const response = await fetch(url, { headers: { accept: "application/json" } });
  if (!response.ok) {
    if (response.status === 404 && MODE === "static") {
      // A missing file in static mode means the exporter has not run for this
      // combination, which is a different problem from a server error and worth
      // saying so rather than surfacing a bare 404.
      throw new Error(
        `${what} has not been precomputed. Run \`make export\` and redeploy, or ` +
          `pick one of the combinations the site was built with.`,
      );
    }
    throw new Error(`${what}: ${response.status} ${response.statusText}`);
  }
  return (await response.json()) as T;
}

/** Query string for the live API. Unused in static mode, where the path carries it. */
function qs(params: Record<string, string | number>): string {
  return new URLSearchParams(
    Object.entries(params).map(([k, v]) => [k, String(v)]),
  ).toString();
}

export const source = {
  mode: MODE,

  async manifest(): Promise<Manifest | null> {
    // Only static builds have one. In api mode the API is the source of truth for
    // what exists, so there is nothing to read.
    if (MODE === "api") return null;
    return getJson<Manifest>(`${DATA}/manifest.json`, "The data manifest");
  },

  async products(): Promise<string[]> {
    if (MODE === "api") return getJson<string[]>(`${API_BASE}/api/products?`, "Products");
    const m = await source.manifest();
    return m?.products ?? [];
  },

  async strategies(): Promise<StrategyInfo[]> {
    if (MODE === "api") {
      return getJson<StrategyInfo[]>(`${API_BASE}/api/strategies?`, "Strategies");
    }
    const m = await source.manifest();
    // The manifest carries names only. Everything else a UI needs comes from the
    // backtest payloads, and `leaks_by_design` is recoverable from the name of the
    // one strategy that is deliberately broken.
    return (m?.strategies ?? []).map((name) => ({
      name,
      interval: m?.interval ?? "1d",
      is_fittable: name !== "sma_crossover",
      params: {},
      summary: null,
      leaks_by_design: name === "rf_leaky_demo",
    }));
  },

  async datasource(product: string, interval = "1d"): Promise<DataSourceInfo> {
    if (MODE === "api") {
      return getJson<DataSourceInfo>(
        `${API_BASE}/api/datasource?${qs({ product, interval })}`,
        "Data provenance",
      );
    }
    return getJson<DataSourceInfo>(
      `${DATA}/datasource-${product}.json`,
      "Data provenance",
    );
  },

  async candles(product: string, interval = "1d", limit = 200): Promise<CandleSeries> {
    if (MODE === "api") {
      return getJson<CandleSeries>(
        `${API_BASE}/api/candles?${qs({ product, interval, limit })}`,
        "Candles",
      );
    }
    return getJson<CandleSeries>(`${DATA}/candles-${product}.json`, "Candles");
  },

  async signal(product: string, strategy: string): Promise<SignalResponse> {
    if (MODE === "api") {
      return getJson<SignalResponse>(
        `${API_BASE}/api/signal?${qs({ product, strategy })}`,
        "The signal",
      );
    }
    return getJson<SignalResponse>(
      `${DATA}/signal-${product}-${strategy}.json`,
      "The signal",
    );
  },

  async backtest(
    product: string,
    strategy: string,
    folds: number,
    cost: CostScenario,
  ): Promise<BacktestResponse> {
    if (MODE === "api") {
      return getJson<BacktestResponse>(
        `${API_BASE}/api/backtest?${qs({
          product,
          strategy,
          n_splits: folds,
          fee_bps: cost.fee_bps,
          slippage_bps: cost.slippage_bps,
        })}`,
        "The backtest",
      );
    }
    // The static files carry the equity curve as parallel arrays of dates and values,
    // which is a third of the size of a list of objects. Expanding it here rather than
    // teaching the chart a second shape keeps both modes on one interface, which is the
    // whole point of this module.
    const raw = await getJson<CompactBacktest>(
      `${DATA}/backtest-${product}-${strategy}-${folds}-${cost.fee_bps}-${cost.slippage_bps}.json`,
      "This backtest",
    );
    return { ...raw, equity: expandEquity(raw.equity) };
  },

  async compare(
    product: string,
    folds: number,
    cost: CostScenario,
    strategies: string[],
  ): Promise<ComparisonResponse> {
    if (MODE === "api") {
      return getJson<ComparisonResponse>(
        `${API_BASE}/api/compare?${qs({
          product,
          strategies: strategies.join(","),
          n_splits: folds,
          fee_bps: cost.fee_bps,
          slippage_bps: cost.slippage_bps,
        })}`,
        "The comparison",
      );
    }
    return getJson<ComparisonResponse>(
      `${DATA}/compare-${product}-${folds}-${cost.fee_bps}-${cost.slippage_bps}.json`,
      "This comparison",
    );
  },
};
