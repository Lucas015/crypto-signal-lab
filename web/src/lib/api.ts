/** Typed fetch helpers and a small polling hook. */

"use client";

import { useEffect, useRef, useState } from "react";
import type {
  BacktestResponse,
  ComparisonResponse,
  DataSourceInfo,
  Health,
  SignalResponse,
  StrategyInfo,
} from "./types";

/**
 * Where the API lives.
 *
 * Empty means **same origin** — the deployed and containerised shape, where nginx
 * serves the dashboard and mounts the API under /api and /ws on one hostname. That
 * needs no CORS grant and bakes no hostname into the bundle.
 *
 * The native dev loop sets `NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000` in
 * `web/.env.local`, because there the API is a separate process on another port.
 * `NEXT_PUBLIC_*` is inlined at build time, so this is a build-time decision.
 */
export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "").replace(/\/$/, "");

export function wsUrl(path: string, params: Record<string, string>): string {
  // Same-origin: derive ws:// or wss:// from however the page itself was loaded,
  // so this works unchanged behind TLS.
  const origin =
    API_BASE || (typeof window === "undefined" ? "" : window.location.origin);
  const base = origin.replace(/^http/, "ws");
  return `${base}${path}?${new URLSearchParams(params)}`;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly retryable = false,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function get<T>(path: string, params: Record<string, string | number> = {}) {
  const query = new URLSearchParams(
    Object.entries(params).map(([k, v]) => [k, String(v)]),
  );
  const response = await fetch(`${API_BASE}${path}?${query}`, {
    headers: { accept: "application/json" },
  });

  if (!response.ok) {
    // The API returns {detail, retryable?} — surface both so the UI can tell a
    // caller mistake (404) from "the backtest is still warming up" (503).
    let detail = `${response.status} ${response.statusText}`;
    let retryable = response.status === 503;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
      if (typeof body?.retryable === "boolean") retryable = body.retryable;
    } catch {
      /* non-JSON error body; the status line will do */
    }
    throw new ApiError(response.status, detail, retryable);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => get<Health>("/health"),
  products: () => get<string[]>("/api/products"),
  datasource: (product: string, interval = "1d") =>
    get<DataSourceInfo>("/api/datasource", { product, interval }),
  strategies: () => get<StrategyInfo[]>("/api/strategies"),
  features: () => get<Record<string, string>>("/api/features"),
  signal: (product: string, strategy: string) =>
    get<SignalResponse>("/api/signal", { product, strategy }),
  backtest: (params: {
    product: string;
    strategy: string;
    n_splits: number;
    fee_bps: number;
    slippage_bps: number;
  }) => get<BacktestResponse>("/api/backtest", params),
  compare: (params: {
    product: string;
    strategies: string;
    n_splits: number;
    fee_bps: number;
    slippage_bps: number;
  }) => get<ComparisonResponse>("/api/compare", params),
};

export interface AsyncState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  /** True while refetching with data already on screen — for a subtle indicator
   * rather than tearing the page down to a spinner. */
  refreshing: boolean;
  reload: () => void;
}

/**
 * Fetch whenever `key` changes, with stale-while-revalidate.
 *
 * The request identity is a plain string rather than a dependency array, and the
 * settled state carries the key it belongs to. Two things fall out of that:
 *
 * - **No state is set synchronously in the effect body.** `loading` and `refreshing`
 *   are *derived* by comparing the stored key with the current one, so the effect
 *   only ever calls `setState` from a resolved promise. Setting it synchronously
 *   would trigger a second render pass on every key change.
 * - **A slow response cannot overwrite a newer one.** Cold backtests take seconds;
 *   without this, switching strategies twice quickly leaves whichever request
 *   happened to finish last on screen, silently mismatched with the controls.
 *
 * Previous data stays visible while the next request is in flight, which is why the
 * page does not collapse to a spinner when you nudge a fee by 1 bp.
 */
export function useAsync<T>(fetcher: () => Promise<T>, key: string): AsyncState<T> {
  const [settled, setSettled] = useState<{
    key: string;
    data: T | null;
    error: string | null;
  }>({ key: "", data: null, error: null });
  const [nonce, setNonce] = useState(0);

  // Held in a ref so a new closure each render does not retrigger the effect —
  // `key` is the sole declaration of what identifies this request. The ref is
  // refreshed in an effect rather than during render (writing a ref while
  // rendering breaks under concurrent rendering), and this effect is declared
  // *before* the fetching one so it has already run by the time a fetch fires in
  // the same commit.
  const latest = useRef(fetcher);
  useEffect(() => {
    latest.current = fetcher;
  });

  const requestKey = `${key}#${nonce}`;

  useEffect(() => {
    let cancelled = false;

    latest
      .current()
      .then((value) => {
        if (!cancelled) setSettled({ key: requestKey, data: value, error: null });
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setSettled({
            key: requestKey,
            data: null,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [requestKey]);

  const isCurrent = settled.key === requestKey;
  const data = isCurrent ? settled.data : settled.data;

  return {
    data,
    error: isCurrent ? settled.error : null,
    loading: !isCurrent && settled.data === null,
    refreshing: !isCurrent && settled.data !== null,
    reload: () => setNonce((n) => n + 1),
  };
}
