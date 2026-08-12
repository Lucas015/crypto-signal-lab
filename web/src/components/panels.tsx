"use client";

import {
  ago,
  dateTime,
  humanise,
  num,
  pct,
  pctPoints,
  shortDate,
  signed,
  until,
  utcClock,
} from "@/lib/format";
import type {
  BacktestResponse,
  ComparisonRow,
  DataSourceInfo,
  LeakageReport,
  SignalResponse,
} from "@/lib/types";
import type { ExchangeState } from "@/lib/useCoinbase";

/* --- small pieces ------------------------------------------------------- */

export function StatTile({
  label,
  value,
  hint,
  color,
}: {
  label: string;
  value: string;
  hint?: string;
  color?: string;
}) {
  return (
    <div>
      <div className="stat-label">{label}</div>
      {/* The value wears ink, not the series colour — a coloured number beside a
          coloured mark reads as decoration and hurts contrast. */}
      <div className="stat-value" style={color ? { color } : undefined}>
        {value}
      </div>
      {hint && <div className="tiny muted">{hint}</div>}
    </div>
  );
}

export function LeakBadge({ flagged }: { flagged: boolean }) {
  // Status colour never travels alone: icon + label carry the meaning.
  return flagged ? (
    <span className="badge badge-critical" title="Leakage detected — see diagnostics">
      ⚠ leaks
    </span>
  ) : (
    <span className="badge badge-ok">✓ clean</span>
  );
}

export function FeedStatus({ exchange }: { exchange: ExchangeState }) {
  // One state to report now, because the browser talks to the exchange directly and
  // there is no intermediate service whose health could differ from the socket's.
  const label = exchange.connected
    ? exchange.price === null
      ? "waiting"
      : "live"
    : "reconnecting";
  return (
    <span className="badge">
      <span className={`dot ${exchange.connected && exchange.price !== null ? "dot-live" : ""}`} />
      {label}
    </span>
  );
}

/* --- live price --------------------------------------------------------- */

export function LivePricePanel({
  product,
  exchange,
}: {
  product: string;
  exchange: ExchangeState;
}) {
  const { price, previousPrice, change24h } = exchange;
  const direction =
    price !== null && previousPrice !== null && price !== previousPrice
      ? price > previousPrice
        ? "up"
        : "down"
      : null;

  return (
    <div className="card">
      <div className="card-head">
        <span className="card-title">{product} · live</span>
        <FeedStatus exchange={exchange} />
      </div>
      <p className="card-sub">
        Straight from the Coinbase public feed to your browser, throttled to about once a
        second.
      </p>

      {price === null ? (
        // Distinguish "no trade has arrived yet" from "the feed is broken" — both
        // show no price, but only one of them is a problem.
        <div className="hero-figure muted" style={{ fontSize: 22, fontWeight: 500 }}>
          {exchange.connected ? "waiting for first trade…" : "connecting…"}
        </div>
      ) : (
        <div
          /* Keying on price restarts the flash animation on each change. The flash
             is decoration; the number itself is the signal. */
          key={price}
          className={`hero-figure ${direction === "up" ? "flash-up" : direction === "down" ? "flash-down" : ""}`}
        >
          {price.toLocaleString(undefined, {
            style: "currency",
            currency: "USD",
            maximumFractionDigits: 2,
          })}
        </div>
      )}

      <div className="small secondary" style={{ marginTop: 6 }}>
        {change24h === null ? (
          <span className="muted">
            {price === null ? "The exchange publishes a tick on every trade." : "24h change unavailable"}
          </span>
        ) : (
          <>
            <strong className="tnum">{pctPoints(change24h)}</strong> over 24h
          </>
        )}
        {exchange.lastTickAt && (
          <span className="muted">
            {" "}
            · last tick {new Date(exchange.lastTickAt).toLocaleTimeString()}
          </span>
        )}
      </div>

      {exchange.error && (
        <div className="notice notice-critical small" style={{ marginTop: 12 }}>
          {exchange.error}
        </div>
      )}
    </div>
  );
}

/* --- crossover meter ---------------------------------------------------- */

/**
 * The signed distance to the 10/60 moving-average crossover.
 *
 * This is the one number on the page that moves continuously, because it is
 * recomputed from the live price against the in-progress bar. It is presented as a
 * diverging meter — the quantity has a meaningful zero and a sign, which is exactly
 * what diverging encoding is for.
 */
export function CrossoverMeter({ gap, live }: { gap: number | null; live: boolean }) {
  const LIMIT = 0.06; // ±6%; beyond that the bar pins and the number carries it
  const clamped = gap === null ? 0 : Math.max(-LIMIT, Math.min(LIMIT, gap));
  const halfWidth = (Math.abs(clamped) / LIMIT) * 50;
  const positive = (gap ?? 0) >= 0;

  return (
    <div className="card">
      <div className="card-head">
        <span className="card-title">Distance to crossover</span>
        {/* Only claim to be live when the recompute is actually running. Before the
            first tick this is the value baked into the signal, which is per-bar. */}
        <span className="badge">{live ? "updates live" : "as of last bar"}</span>
      </div>
      <p className="card-sub">
        (SMA10 − SMA60) / SMA60, recomputed in your browser from the live price. Moves with
        every tick, unlike the signal below.
      </p>

      <div className="stat-value" style={{ marginBottom: 10 }}>
        {gap === null ? "—" : signed(gap * 100, 3) + "%"}
      </div>

      <div
        style={{
          position: "relative",
          height: 12,
          background: "var(--diverge-mid)",
          borderRadius: 6,
          overflow: "hidden",
        }}
        role="img"
        aria-label={`Distance to crossover: ${gap === null ? "unknown" : signed(gap * 100, 3) + " percent"}`}
      >
        <div
          style={{
            position: "absolute",
            top: 0,
            bottom: 0,
            left: positive ? "50%" : `${50 - halfWidth}%`,
            width: `${halfWidth}%`,
            background: positive ? "var(--diverge-pos)" : "var(--diverge-neg)",
            borderRadius: 3,
          }}
        />
        {/* Zero rule sits above the fill so the midpoint is always locatable */}
        <div
          style={{
            position: "absolute",
            left: "50%",
            top: -2,
            bottom: -2,
            width: 2,
            background: "var(--ink)",
            transform: "translateX(-1px)",
          }}
        />
      </div>

      <div className="tiny muted" style={{ display: "flex", justifyContent: "space-between", marginTop: 5 }}>
        <span>−6%</span>
        <span>0</span>
        <span>+6%</span>
      </div>

      <p className="small secondary" style={{ marginTop: 12, marginBottom: 0 }}>
        {gap === null
          ? "Waiting for the first tick."
          : positive
            ? "Short average is above the long one."
            : "Short average is below the long one."}
      </p>
    </div>
  );
}

/* --- signal ------------------------------------------------------------- */

/**
 * The current target position.
 *
 * The staleness notice is not decoration and must not be removed: this signal is a
 * statement about the last *completed* bar. On daily data it will not change until
 * the next one closes, no matter how far the price moves. A dashboard that shows a
 * position next to a live-flickering price, without saying which is which, invites
 * exactly the wrong conclusion.
 */
export function SignalCard({
  signal,
  loading,
  error,
}: {
  signal: SignalResponse | null;
  loading: boolean;
  error: string | null;
}) {
  if (error) {
    return (
      <div className="card">
        <div className="card-head">
          <span className="card-title">Signal</span>
        </div>
        <div className="notice notice-critical small">{error}</div>
      </div>
    );
  }

  if (loading || !signal) {
    return (
      <div className="card">
        <div className="card-head">
          <span className="card-title">Signal</span>
          <span className="badge">fitting…</span>
        </div>
        <p className="card-sub">Training on the full history — this takes a few seconds.</p>
        <div className="skeleton" style={{ height: 30, width: "45%", marginBottom: 10 }} />
        <div className="skeleton" style={{ height: 14, width: "70%" }} />
      </div>
    );
  }

  const long = signal.position > 0;

  return (
    <div className="card">
      <div className="card-head">
        <span className="card-title">Signal · {signal.strategy}</span>
        <span className="badge">{signal.interval} bars</span>
      </div>
      <p className="card-sub">Target position for the next bar, from a model fitted on all history.</p>

      <div style={{ display: "flex", gap: 28, flexWrap: "wrap", marginBottom: 14 }}>
        <StatTile
          label="Direction"
          value={signal.direction}
          color={long ? "var(--series-1)" : undefined}
        />
        <StatTile
          label="Position"
          value={pct(signal.position, 1)}
          hint={long ? "fraction of equity long" : "flat"}
        />
        <StatTile
          label="P(up)"
          value={signal.probability === null ? "—" : pct(signal.probability, 1)}
          hint={signal.probability === null ? "rule-based, no probability" : undefined}
        />
      </div>

      <div className="notice small">
        <strong>
          From the {shortDate(signal.as_of)} bar, which closed {ago(signal.bar_age_hours)}
        </strong>
        .
        <br />
        This is a statement about the last completed bar, so it does <strong>not</strong>{" "}
        move with the live price. The next bar closes at {utcClock(signal.next_bar_at)}, and
        nothing can change this reading before then.
      </div>

      <div className="tiny muted" style={{ marginTop: 8 }}>
        Next signal {until(signal.next_bar_at)} · one per {signal.interval} bar
      </div>

      <div className="tiny muted" style={{ marginTop: 10 }}>
        Trained on {signal.trained_on_bars.toLocaleString()} labelled bars · fitted{" "}
        {dateTime(signal.fitted_at)}
      </div>
    </div>
  );
}

/* --- comparison --------------------------------------------------------- */

const COLUMNS: { key: keyof ComparisonRow; digits: number; percent?: boolean }[] = [
  { key: "sharpe", digits: 2 },
  { key: "cagr", digits: 1, percent: true },
  { key: "max_drawdown", digits: 1, percent: true },
  { key: "calmar", digits: 2 },
  { key: "n_trades", digits: 0 },
  { key: "exposure", digits: 0, percent: true },
  { key: "oos_accuracy", digits: 1, percent: true },
];

export function ComparisonTable({
  rows,
  colours,
  loading,
  error,
}: {
  rows: ComparisonRow[] | null;
  colours: Record<string, string>;
  loading: boolean;
  error?: string | null;
}) {
  return (
    <div className="card">
      <div className="card-head">
        <span className="card-title">Strategies, same folds and same costs</span>
      </div>
      <p className="card-sub">
        Sorted by Sharpe. Buy-and-hold is always shown: a trend strategy in a bull market
        beats zero without beating the asset.
      </p>

      {error ? (
        <div className="notice notice-critical small">{error}</div>
      ) : loading && !rows ? (
        <div className="skeleton" style={{ height: 150 }} />
      ) : !rows ? (
        <div className="notice small">No results.</div>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                {COLUMNS.map((c) => (
                  <th key={String(c.key)}>{humanise(String(c.key))}</th>
                ))}
                <th>Leakage</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const benchmark = row.strategy === "buy_and_hold";
                return (
                  <tr
                    key={row.strategy}
                    className={`${benchmark ? "is-benchmark" : ""} ${row.leakage_flagged ? "is-leaky" : ""}`}
                  >
                    <td className="name">
                      <span
                        className="swatch"
                        style={{ background: colours[row.strategy] ?? "var(--reference)" }}
                      />
                      {row.strategy}
                    </td>
                    {COLUMNS.map((c) => {
                      const value = row[c.key] as number | null;
                      return (
                        <td key={String(c.key)}>
                          {c.percent ? pct(value, c.digits) : num(value, c.digits)}
                        </td>
                      );
                    })}
                    <td>{benchmark ? "—" : <LeakBadge flagged={row.leakage_flagged} />}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* --- diagnostics -------------------------------------------------------- */

export function DiagnosticsPanel({
  report,
  strategy,
}: {
  report: LeakageReport | null;
  strategy: string;
}) {
  return (
    <div className="card">
      <div className="card-head">
        <span className="card-title">Leakage diagnostics</span>
        {report && <LeakBadge flagged={!report.passed} />}
      </div>
      <p className="card-sub">
        Automated checks on <span className="mono">{strategy}</span>: does the target resolve
        after the features that predict it, and can any single feature reproduce it?
      </p>

      {!report ? (
        <div className="skeleton" style={{ height: 60 }} />
      ) : report.findings.length === 0 ? (
        <div className="notice small">No findings.</div>
      ) : (
        <div style={{ display: "grid", gap: 8 }}>
          {report.findings.map((finding, i) => (
            <div
              key={`${finding.check}-${i}`}
              className={`notice small ${finding.severity === "critical" ? "notice-critical" : ""}`}
            >
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 3 }}>
                <span
                  className={`badge ${
                    finding.severity === "critical"
                      ? "badge-critical"
                      : finding.severity === "warning"
                        ? "badge-warning"
                        : ""
                  }`}
                >
                  {finding.severity}
                </span>
                <span className="mono tiny">{finding.check}</span>
              </div>
              {finding.message}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* --- backtest summary --------------------------------------------------- */

export function BacktestSummary({ backtest }: { backtest: BacktestResponse }) {
  const purged = backtest.folds.map((f) => f.purged);
  const purgeRange =
    purged.length === 0
      ? "—"
      : Math.min(...purged) === Math.max(...purged)
        ? `${purged[0]}`
        : `${Math.min(...purged)}–${Math.max(...purged)}`;

  return (
    <div className="small secondary" style={{ display: "grid", gap: 3 }}>
      <div>
        <strong>{backtest.n_splits} folds</strong> · {backtest.equity.length.toLocaleString()}{" "}
        out-of-sample bars · {shortDate(backtest.oos_start)} to {shortDate(backtest.oos_end)}
      </div>
      <div>
        {purgeRange} samples purged per fold · execution lag {backtest.execution_lag} bar
        {backtest.execution_lag === 1 ? "" : "s"} · {backtest.fee_bps} bps fee +{" "}
        {backtest.slippage_bps} bps slippage per side
      </div>
      <div className="tiny muted">
        Target: <span className="mono">{backtest.label}</span> · computed{" "}
        {dateTime(backtest.computed_at)}
        {backtest.cached && " · cached"}
      </div>
    </div>
  );
}

/* --- provenance --------------------------------------------------------- */

/**
 * Where the numbers came from.
 *
 * Not only a courtesy. The same pair prices differently across venues, so a result is
 * underspecified without naming the source it was computed from, and the bar count and
 * date range are the other half of that specification. Serving all of it from the API
 * rather than hardcoding it here means the panel cannot describe a source the service
 * is not actually using.
 */
export function DataSourcePanel({
  source,
  mode,
}: {
  source: DataSourceInfo | null;
  mode: "api" | "static";
}) {
  if (!source) {
    return (
      <div className="card">
        <div className="card-head">
          <span className="card-title">Data</span>
        </div>
        <div className="skeleton" style={{ height: 48 }} />
      </div>
    );
  }

  return (
    <div className="card">
      <div className="card-head">
        <span className="card-title">Data</span>
        {source.is_synthetic ? (
          <span className="badge badge-critical">not real prices</span>
        ) : (
          <span className="badge badge-ok">live venue</span>
        )}
      </div>

      <div style={{ display: "flex", gap: 28, flexWrap: "wrap", marginBottom: 12 }}>
        <StatTile label="Source" value={source.name} />
        <StatTile label="Bars" value={source.bars.toLocaleString()} />
        <StatTile
          label="Range"
          value={`${shortDate(source.first_bar)} to ${shortDate(source.last_bar)}`}
        />
      </div>

      <p className="small secondary" style={{ margin: 0 }}>
        {mode === "static"
          ? "Results are precomputed by a scheduled job and served as static files, so this " +
            "page has no backend. "
          : "Results are computed on request by the local API service. "}
        {source.attribution}
        {source.docs_url && (
          <>
            {" "}
            <a href={source.docs_url} target="_blank" rel="noreferrer noopener">
              API documentation
            </a>
            .
          </>
        )}
      </p>
    </div>
  );
}

/** Shown at the top when the service is not serving market data at all. */
export function SyntheticBanner({ source }: { source: DataSourceInfo | null }) {
  if (!source?.is_synthetic) return null;
  return (
    <div className="notice notice-critical" style={{ marginBottom: 16 }}>
      <strong>These are generated bars, not market data.</strong> The service is running
      on <span className="mono">csl.synthetic_ohlcv</span>, which has no exploitable
      structure by construction. Everything below is arithmetic on noise and says nothing
      about any market.
    </div>
  );
}
