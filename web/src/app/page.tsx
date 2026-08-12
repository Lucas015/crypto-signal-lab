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
import { useAsync } from "@/lib/api";
import { num, pct, shortDate } from "@/lib/format";
import {
  COST_SCENARIOS,
  DEFAULT_FOLDS,
  DEFAULT_SCENARIO,
  FOLD_COUNTS,
  findScenario,
  scenarioKey,
  scenarioLabel,
} from "@/lib/scenarios";
import { MODE, source } from "@/lib/source";
import type { EquityPoint } from "@/lib/types";
import { useCoinbase, useLiveCrossover } from "@/lib/useCoinbase";

/** Series colours are assigned by strategy identity, in fixed slot order.
 *
 * Assigned by *identity*, never by rank: if a filter reorders the comparison table,
 * a strategy must keep its colour. Repainting the survivors of a filter is how a
 * reader learns the wrong thing from two consecutive screenshots. */
const SLOTS = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];

export default function Page() {
  const [product, setProduct] = useState("BTC-USD");
  const [strategy, setStrategy] = useState("rf_direction");
  const [folds, setFolds] = useState(DEFAULT_FOLDS);
  const [costKey, setCostKey] = useState(scenarioKey(DEFAULT_SCENARIO));
  const cost = findScenario(costKey);

  // Live price comes from the exchange directly, in both modes, so it works with no
  // backend of ours anywhere.
  const exchange = useCoinbase(product);

  // `useAsync` keys on a string rather than a dependency array; see its docstring.
  // The key must name every input the request depends on.
  const scenarioTag = `${folds}:${costKey}`;

  const products = useAsync(() => source.products(), "products");
  const strategies = useAsync(() => source.strategies(), "strategies");
  const provenance = useAsync(() => source.datasource(product), `datasource:${product}`);
  const candles = useAsync(() => source.candles(product), `candles:${product}`);
  const signal = useAsync(
    () => source.signal(product, strategy),
    `signal:${product}:${strategy}`,
  );
  const backtest = useAsync(
    () => source.backtest(product, strategy, folds, cost),
    `backtest:${product}:${strategy}:${scenarioTag}`,
  );

  const allNames = useMemo(
    () => (strategies.data ?? []).map((s) => s.name),
    [strategies.data],
  );
  const comparison = useAsync(
    () =>
      allNames.length
        ? source.compare(product, folds, cost, allNames)
        : Promise.resolve(null),
    `compare:${product}:${allNames.join(",")}:${scenarioTag}`,
  );

  // Recomputed in the browser on every tick, against the closes that shipped with the
  // data. Falls back to the value baked into the signal before the first tick lands.
  const liveGap = useLiveCrossover(candles.data?.candles, exchange.price);
  const gap = liveGap ?? signal.data?.sma_gap ?? null;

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
          <span className="muted">Research tool, not financial advice.</span>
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
          <label htmlFor="cost">Fee + slippage</label>
          <select id="cost" value={costKey} onChange={(e) => setCostKey(e.target.value)}>
            {COST_SCENARIOS.map((s) => (
              <option key={scenarioKey(s)} value={scenarioKey(s)}>
                {scenarioLabel(s)}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="folds">Folds</label>
          <select
            id="folds"
            value={folds}
            onChange={(e) => setFolds(Number.parseInt(e.target.value, 10))}
          >
            {FOLD_COUNTS.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </div>

        <button
          onClick={() => {
            backtest.reload();
            comparison.reload();
            signal.reload();
          }}
        >
          Refresh
        </button>
      </div>

      <SyntheticBanner source={provenance.data} />

      {selected?.leaks_by_design && (
        <div className="notice notice-critical" style={{ marginBottom: 16 }}>
          <strong>⚠ {selected.name} is deliberately broken.</strong> Its target is the
          <em> current </em> moving-average state, which one of its own features reproduces
          exactly. It scores ~99% accuracy and forecasts nothing. It is here as a
          demonstration, not a candidate.
        </div>
      )}

      <div className="grid grid-hero" style={{ marginBottom: 16 }}>
        <LivePricePanel product={product} exchange={exchange} />
        <CrossoverMeter gap={gap} live={liveGap !== null} />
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
          error={comparison.error}
        />
      </div>

      <DiagnosticsPanel report={backtest.data?.leakage ?? null} strategy={strategy} />

      <div style={{ marginTop: 16 }}>
        <DataSourcePanel source={provenance.data} mode={MODE} />
      </div>

      <footer>
        <p style={{ margin: 0 }}>
          Backtested on historical data with modelled costs. Simulated past performance is not
          indicative of future results. Nothing here is financial advice or a recommendation to
          trade.
        </p>
        <p style={{ margin: "8px 0 0" }} className="tiny">
          Signals are computed from completed bars and do not update between them. Live price
          comes from the exchange directly, and the crossover meter is recomputed in your
          browser from it.
        </p>
      </footer>
    </main>
  );
}
