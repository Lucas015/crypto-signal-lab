/**
 * Response types, mirroring `api/src/cslapi/schemas.py`.
 *
 * That file is the source of truth. It is also published as an OpenAPI schema at
 * `${API_BASE}/openapi.json`, so these can be regenerated rather than maintained
 * by hand if they ever start to drift:
 *
 *   npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/lib/api-schema.ts
 *
 * Kept hand-written for now because the surface is small and it avoids a codegen
 * step that needs the API running at build time.
 *
 * Note the nullable numbers. Sharpe is undefined for a constant return series and
 * ROC-AUC for a single-class fold; the API sends `null` rather than a misleading
 * zero, so every consumer has to handle it.
 */

export interface Health {
  status: string;
  api_version: string;
  core_version: string;
  uptime_seconds: number;
  live_feed_enabled: boolean;
  live_feed_connected: boolean;
}

/** What the static export produced, so the UI only offers what exists on disk. */
export interface Manifest {
  generated_at: string;
  interval: string;
  is_synthetic: boolean;
  products: string[];
  strategies: string[];
  fold_counts: number[];
  cost_scenarios: { fee_bps: number; slippage_bps: number }[];
  note: string;
}

export interface Candle {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface CandleSeries {
  product: string;
  interval: string;
  count: number;
  candles: Candle[];
}

export interface DataSourceInfo {
  name: string;
  /** True when these are generated bars. The UI must say so when it is. */
  is_synthetic: boolean;
  attribution: string;
  docs_url: string | null;
  product: string;
  interval: string;
  bars: number;
  first_bar: string;
  last_bar: string;
}

export interface StrategyInfo {
  name: string;
  interval: string;
  is_fittable: boolean;
  params: Record<string, unknown>;
  summary: string | null;
  /** True for the deliberately broken demonstration baseline. Label it, never hide it. */
  leaks_by_design: boolean;
}

export interface SignalResponse {
  product: string;
  interval: string;
  strategy: string;
  /** Opening timestamp of the bar this came from, which is how exchanges label candles. */
  as_of: string;
  /** When that bar closed, so the instant the signal became knowable. */
  bar_close: string;
  /** Hours since the bar CLOSED, not since it opened. */
  bar_age_hours: number;
  /** When the next bar closes. Nothing can change the signal before then. */
  next_bar_at: string;
  position: number;
  probability: number | null;
  direction: "long" | "flat";
  /** Signed distance to the 10/60 crossover. Unlike `position`, this moves with price. */
  sma_gap: number | null;
  features: Record<string, number>;
  trained_on_bars: number;
  fitted_at: string;
  disclaimer: string;
}

export interface FoldRow {
  fold: number;
  train_start: string;
  train_end: string;
  test_start: string;
  test_end: string;
  n_train: number;
  n_test: number;
  purged: number;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  /** Proper scoring rule. ln(2) = 0.693 is what an uninformative forecast scores. */
  log_loss: number | null;
}

export interface EquityPoint {
  timestamp: string;
  equity: number;
  benchmark_equity: number;
  drawdown: number;
  position: number;
}

export interface LeakageFinding {
  check: string;
  severity: "critical" | "warning" | "info";
  message: string;
}

export interface LeakageReport {
  passed: boolean;
  findings: LeakageFinding[];
}

export type Stats = Record<string, number | null>;

export interface BacktestResponse {
  product: string;
  interval: string;
  strategy: string;
  params: Record<string, unknown>;
  label: string;
  n_splits: number;
  fee_bps: number;
  slippage_bps: number;
  execution_lag: number;
  oos_start: string;
  oos_end: string;
  stats: Stats;
  benchmark_stats: Stats;
  oos_accuracy: number;
  folds: FoldRow[];
  equity: EquityPoint[];
  leakage: LeakageReport;
  computed_at: string;
  cached: boolean;
  disclaimer: string;
}

export interface ComparisonRow {
  strategy: string;
  sharpe: number;
  cagr: number;
  max_drawdown: number;
  calmar: number;
  n_trades: number;
  exposure: number;
  oos_accuracy: number | null;
  excess_sharpe_vs_hold: number;
  leakage_flagged: boolean;
}

export interface ComparisonResponse {
  product: string;
  interval: string;
  n_splits: number;
  fee_bps: number;
  slippage_bps: number;
  rows: ComparisonRow[];
  computed_at: string;
}

// --- websocket messages ---------------------------------------------------

export interface SnapshotMessage {
  type: "snapshot";
  product: string;
  strategy: string;
  signal_position: number;
  signal_as_of: string;
  bar_age_hours: number;
  sma_gap: number | null;
  probability: number | null;
  feed_connected: boolean;
  disclaimer: string;
}

export interface TickMessage {
  type: "tick";
  product: string;
  price: number;
  timestamp: string;
  change_24h_pct: number | null;
  /** Recomputed against the in-progress bar, so these DO move between bars. */
  indicators: Record<string, number>;
}

export interface HeartbeatMessage {
  type: "heartbeat";
  feed_connected: boolean;
}

export interface ErrorMessage {
  type: "error";
  message: string;
}

export type StreamMessage =
  | SnapshotMessage
  | TickMessage
  | HeartbeatMessage
  | ErrorMessage;
