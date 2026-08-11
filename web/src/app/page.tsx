"use client";

import { useMemo, useState } from "react";
import { LineChart, type SeriesSpec } from "@/components/LineChart";
import {
  BacktestSummary,
  ComparisonTable,
  CrossoverMeter,
  DataSourcePanel,
  DiagnosticsPanel,
  LivePricePanel,
  SignalCard,
  StatTile,
  SyntheticBanner,
} from "@/components/panels";
import { api, useAsync } from "@/lib/api";
import { num, pct, shortDate } from "@/lib/format";
import type { EquityPoint } from "@/lib/types";
import { useStream } from "@/lib/useStream";

/** Series colours are assigned by strategy identity, in fixed slot order.
 *
 * Assigned by *identity*, never by rank: if a filter reorders the comparison table,
 * a strategy must keep its colour. Repainting the survivors of a filter is how a
 * reader learns the wrong thing from two consecutive screenshots. */
const SLOTS = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];

export default function Page() {
  const [product, setProduct] = useState("BTC-USD");
  const [strategy, setStrategy] = useState("rf_direction");
  const [feeBps, setFeeBps] = useState(10);
  const [slippageBps, setSlippageBps] = useState(5);
  const [nSplits, setNSplits] = useState(5);

  const stream = useStream(product, strategy);

  // `useAsync` keys on a string rather than a dependency array — see its docstring.
  // The key must name every input the request depends on.
  const costKey = `${nSplits}:${feeBps}:${slippageBps}`;

  const products = useAsync(() => api.products(), "products");
  const source = useAsync(() => api.datasource(product), `datasource:${product}`);
  const strategies = useAsync(() => api.strategies(), "strategies");
  const signal = useAsync(() => api.signal(product, strategy), `signal:${product}:${strategy}`);

  const backtest = useAsync(
    () =>
      api.backtest({
        product,
        strategy,
        n_splits: nSplits,
        fee_bps: feeBps,
        slippage_bps: slippageBps,
      }),
    `backtest:${product}:${strategy}:${costKey}`,
  );

  const allNames = useMemo(
    () => (strategies.data ?? []).map((s) => s.name).join(","),
    [strategies.data],
  );
  const comparison = useAsync(
    () =>
      allNames
        ? api.compare({
            product,
            strategies: allNames,
            n_splits: nSplits,
            fee_bps: feeBps,
            slippage_bps: slippageBps,
          })
        : Promise.resolve(null),
    `compare:${product}:${allNames}:${costKey}`,
  );

  /** Stable colour per strategy, in registry order. buy-and-hold is chrome. */
  const colours = useMemo(() => {
    const map: Record<string, string> = { buy_and_hold: "var(--reference)" };
    (strategies.data ?? []).forEach((s, i) => {
      map[s.name] = SLOTS[i % SLOTS.length]!;
    });
    return map;
  }, [strategies.data]);

  const equitySeries: SeriesSpec<EquityPoint>[] = [
    {
      key: "equity",
      label: strategy,
      color: colours[strategy] ?? "var(--series-1)",
      value: (p) => p.equity,
    },
    {
      key: "benchmark",
      label: "buy & hold",
      color: "var(--reference)",
      value: (p) => p.benchmark_equity,
      dashed: true,
    },
  ];

  const selected = strategies.data?.find((s) => s.name === strategy);
  const stats = backtest.data?.stats;
  const benchStats = backtest.data?.benchmark_stats;

  return (
    <main className="shell">
      <header style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 22, letterSpacing: "-0.02em" }}>crypto-signal-lab</h1>
        <p className="secondary small" style={{ margin: "6px 0 0", maxWidth: 660 }}>
          Purged walk-forward evaluation of crypto trading signals, with trading costs charged
          and execution lagged. Out-of-sample results only.{" "}
          <span className="muted">Research tool — not financial advice.</span>
        </p>
      </header>

      {/* Filters in one row above the charts */}
      <div className="controls">
        <div className="field">
          <label htmlFor="product">Market</label>
          <select id="product" value={product} onChange={(e) => setProduct(e.target.value)}>
            {(products.data ?? [product]).map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="strategy">Strategy</label>
          <select id="strategy" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            {(strategies.data ?? []).map((s) => (
              <option key={s.name} value={s.name}>
                {s.name}
                {s.leaks_by_design ? "  (leaks by design)" : ""}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="fee">Fee bps/side</label>
          <input
            id="fee"
            type="number"
            min={0}
            max={200}
            step={1}
            value={feeBps}
            onChange={(e) => setFeeBps(clampInt(e.target.value, 0, 200, 10))}
          />
        </div>

        <div className="field">
          <label htmlFor="slip">Slippage bps</label>
          <input
            id="slip"
            type="number"
            min={0}
            max={200}
            step={1}
            value={slippageBps}
            onChange={(e) => setSlippageBps(clampInt(e.target.value, 0, 200, 5))}
          />
        </div>

        <div className="field">
          <label htmlFor="splits">Folds</label>
          <input
            id="splits"
            type="number"
            min={2}
            max={10}
            step={1}
            value={nSplits}
            onChange={(e) => setNSplits(clampInt(e.target.value, 2, 10, 5))}
          />
        </div>

        <button onClick={() => { backtest.reload(); comparison.reload(); signal.reload(); }}>
          Refresh
        </button>
      </div>

      <SyntheticBanner source={source.data} />

      {selected?.leaks_by_design && (
        <div className="notice notice-critical" style={{ marginBottom: 16 }}>
          <strong>⚠ {selected.name} is deliberately broken.</strong> Its target is the
          <em> current </em> moving-average state, which one of its own features reproduces
          exactly. It scores ~99% accuracy and forecasts nothing. It is here as a
          demonstration, not a candidate.
        </div>
      )}

      <div className="grid grid-hero" style={{ marginBottom: 16 }}>
        <LivePricePanel product={product} stream={stream} />
        <CrossoverMeter gap={stream.indicators["sma_gap_10_60"] ?? signal.data?.sma_gap ?? null} />
      </div>

      <div style={{ marginBottom: 16 }}>
        <SignalCard signal={signal.data} loading={signal.loading} error={signal.error} />
      </div>

      {/* Equity */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head">
          <span className="card-title">Out-of-sample equity, net of costs</span>
          {backtest.refreshing && <span className="badge refreshing">updating…</span>}
        </div>
        <p className="card-sub">
          Growth of 1 unit over the union of the test folds. No part of this curve comes from a
          period the model trained on.
        </p>

        {backtest.error ? (
          <div className="notice notice-critical small">{backtest.error}</div>
        ) : backtest.loading && !backtest.data ? (
          <div className="skeleton" style={{ height: 280 }} />
        ) : backtest.data ? (
          <>
            <div style={{ display: "flex", gap: 28, flexWrap: "wrap", marginBottom: 8 }}>
              <StatTile label="Sharpe" value={num(stats?.sharpe, 2)} />
              <StatTile
                label="vs buy & hold"
                value={num(
                  stats?.sharpe != null && benchStats?.sharpe != null
                    ? stats.sharpe - benchStats.sharpe
                    : null,
                  2,
                )}
                hint={`hold: ${num(benchStats?.sharpe, 2)}`}
              />
              <StatTile label="CAGR" value={pct(stats?.cagr, 1)} />
              <StatTile label="Max drawdown" value={pct(stats?.max_drawdown, 1)} />
              <StatTile label="Accuracy" value={pct(backtest.data.oos_accuracy, 1)} />
              <StatTile label="Trades" value={num(stats?.n_trades, 0)} />
            </div>

            <LineChart
              data={backtest.data.equity}
              x={(p) => new Date(p.timestamp).getTime()}
              series={equitySeries}
              height={300}
              baseline={1}
              yFormat={(v) => `${v.toFixed(1)}×`}
              xFormat={(v) => shortDate(new Date(v).toISOString())}
              tooltipFormat={(v) => `${v.toFixed(3)}×`}
              yLabel="equity"
            />

            <div style={{ marginTop: 12 }}>
              <BacktestSummary backtest={backtest.data} />
            </div>
          </>
        ) : null}
      </div>

      <div style={{ marginBottom: 16 }}>
        <ComparisonTable
          rows={comparison.data?.rows ?? null}
          colours={colours}
          loading={comparison.loading}
        />
      </div>

      <DiagnosticsPanel report={backtest.data?.leakage ?? null} strategy={strategy} />

      <div style={{ marginTop: 16 }}>
        <DataSourcePanel source={source.data} />
      </div>

      <footer>
        <p style={{ margin: 0 }}>
          Backtested on historical data with modelled costs. Simulated past performance is not
          indicative of future results. Nothing here is financial advice or a recommendation to
          trade.
        </p>
        <p style={{ margin: "8px 0 0" }} className="tiny">
          Signals are computed from completed bars and do not update between them. Live price and
          indicators come from the exchange feed.
        </p>
      </footer>
    </main>
  );
}

function clampInt(raw: string, min: number, max: number, fallback: number): number {
  const parsed = Number.parseInt(raw, 10);
  if (Number.isNaN(parsed)) return fallback;
  return Math.min(Math.max(parsed, min), max);
}
