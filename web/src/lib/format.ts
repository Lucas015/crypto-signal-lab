/** Display formatting.
 *
 * Every formatter takes `number | null | undefined` and renders an em dash for
 * absent values. The API sends `null` for genuinely undefined statistics, and "—"
 * says that honestly where "0.00" would invent a result.
 */

const DASH = "—";

export function num(
  value: number | null | undefined,
  digits = 2,
  options: Intl.NumberFormatOptions = {},
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  return value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    ...options,
  });
}

export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  return `${(value * 100).toFixed(digits)}%`;
}

/** Already-in-percent values, e.g. a 24h change of -0.7. */
export function pctPoints(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}%`;
}

export function money(value: number | null | undefined, currency = "USD"): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  return value.toLocaleString(undefined, {
    style: "currency",
    currency,
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

export function signed(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

export function shortDate(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? DASH
    : d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? DASH : d.toLocaleString();
}

/** "3 hours ago", for signal staleness. */
export function ago(hours: number | null | undefined): string {
  if (hours === null || hours === undefined || !Number.isFinite(hours)) return DASH;
  if (hours < 1) {
    const mins = Math.max(1, Math.round(hours * 60));
    return `${mins} min${mins === 1 ? "" : "s"} ago`;
  }
  if (hours < 48) {
    const h = Math.round(hours);
    return `${h} hour${h === 1 ? "" : "s"} ago`;
  }
  const days = Math.round(hours / 24);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}

/** "in 9 hours", for when the next bar closes. */
export function until(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const target = new Date(iso).getTime();
  if (Number.isNaN(target)) return DASH;
  const hours = (target - Date.now()) / 3_600_000;
  if (hours <= 0) return "due now";
  if (hours < 1) return `in ${Math.max(1, Math.round(hours * 60))} min`;
  const h = Math.round(hours);
  return `in ${h} hour${h === 1 ? "" : "s"}`;
}

/** "00:00 UTC", so a reader can see the schedule rather than infer it. */
export function utcClock(iso: string | null | undefined): string {
  if (!iso) return DASH;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return DASH;
  return `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")} UTC`;
}

/** Turn `max_drawdown` into `Max drawdown` for table headers and labels. */
export function humanise(key: string): string {
  const special: Record<string, string> = {
    cagr: "CAGR",
    sharpe: "Sharpe",
    sortino: "Sortino",
    calmar: "Calmar",
    oos_accuracy: "Accuracy",
    max_drawdown: "Max drawdown",
    ann_volatility: "Volatility",
    n_trades: "Trades",
    hit_rate: "Hit rate",
    total_return: "Total return",
    excess_sharpe_vs_hold: "vs hold",
  };
  if (special[key]) return special[key];
  return key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}
