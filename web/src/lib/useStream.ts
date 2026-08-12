/** WebSocket hook for the live feed. */

"use client";

import { useEffect, useRef, useState } from "react";
import { wsUrl } from "./api";
import type { StreamMessage } from "./types";

export interface StreamState {
  /** Socket state, not feed state — see `feedConnected`. */
  socketOpen: boolean;
  /**
   * Whether the *server* has an upstream exchange connection. Distinct from
   * `socketOpen`: our socket can be perfectly healthy while the exchange feed is
   * down, and a dashboard that conflates the two shows a green light over frozen
   * numbers.
   */
  feedConnected: boolean;
  price: number | null;
  previousPrice: number | null;
  change24h: number | null;
  /** Recomputed against the in-progress bar. These move continuously. */
  indicators: Record<string, number>;
  /** From the last completed bar. Static between bars, by design. */
  signalPosition: number | null;
  signalAsOf: string | null;
  lastTickAt: number | null;
  error: string | null;
}

const INITIAL: StreamState = {
  socketOpen: false,
  feedConnected: false,
  price: null,
  previousPrice: null,
  change24h: null,
  indicators: {},
  signalPosition: null,
  signalAsOf: null,
  lastTickAt: null,
  error: null,
};

/** Reconnect backoff in ms, capped. Index is the attempt count. */
const BACKOFF = [1000, 2000, 4000, 8000, 15000, 30000];

/**
 * Subscribe to the live feed for one product and strategy.
 *
 * Switching either tears the socket down and opens a new one, and the state has to
 * come back blank rather than showing the previous market's price. Two mechanisms do
 * that between them, and both are needed:
 *
 * `active` is local to a single run of the effect. When the subscription changes, the
 * old run's cleanup sets its own flag false, so a message still in flight from the
 * socket being replaced cannot write into the new subscription's state. A ref would
 * not work here, because every run shares one ref and the new run would immediately
 * re-enable the old closure.
 *
 * `key` records which subscription the stored state belongs to. Every patch stamps
 * the current one and starts from `INITIAL` when the stored key belongs to a previous
 * subscription, which is what clears the old market's numbers on the first message of
 * the new one. Rendering then reads through `key` too, so the gap between switching
 * and the first message shows a blank panel rather than stale data.
 *
 * Neither of these sets state synchronously in the effect body, which would cost an
 * extra render pass on every switch.
 */
export function useStream(product: string, strategy: string): StreamState {
  const subscription = `${product}|${strategy}`;

  const [state, setState] = useState<StreamState & { key: string }>({
    ...INITIAL,
    key: subscription,
  });
  const socket = useRef<WebSocket | null>(null);
  const attempt = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    // Scoped to this run of the effect, so a superseded socket goes quiet for good.
    let active = true;

    const patch = (fn: (s: StreamState) => StreamState) =>
      setState((previous) => {
        if (!active) return previous;
        // Anything stored under a different subscription belongs to the market we
        // just navigated away from, so build on a clean slate instead.
        const base = previous.key === subscription ? previous : INITIAL;
        return { ...fn(base), key: subscription };
      });

    const connect = () => {
      if (!active) return;

      const ws = new WebSocket(wsUrl("/ws/stream", { product, strategy }));
      socket.current = ws;

      ws.onopen = () => {
        attempt.current = 0;
        patch((s) => ({ ...s, socketOpen: true, error: null }));
      };

      ws.onmessage = (event) => {
        let message: StreamMessage;
        try {
          message = JSON.parse(event.data as string) as StreamMessage;
        } catch {
          return; // ignore anything unparseable rather than tearing down
        }

        patch((s) => {
          switch (message.type) {
            case "snapshot":
              return {
                ...s,
                socketOpen: true,
                feedConnected: message.feed_connected,
                signalPosition: message.signal_position,
                signalAsOf: message.signal_as_of,
                indicators:
                  message.sma_gap === null
                    ? s.indicators
                    : { ...s.indicators, sma_gap_10_60: message.sma_gap },
              };
            case "tick":
              return {
                ...s,
                socketOpen: true,
                feedConnected: true,
                // Keep the prior price so the UI can flash direction on change.
                previousPrice: s.price,
                price: message.price,
                change24h: message.change_24h_pct,
                indicators: { ...s.indicators, ...message.indicators },
                // signalPosition/signalAsOf deliberately untouched: they come from
                // the snapshot, which knows which strategy was requested.
                lastTickAt: Date.now(),
              };
            case "heartbeat":
              return { ...s, socketOpen: true, feedConnected: message.feed_connected };
            case "error":
              return { ...s, socketOpen: true, error: message.message };
            default:
              return s;
          }
        });
      };

      ws.onerror = () => {
        // `onerror` carries no useful detail in browsers; `onclose` does the work.
        patch((s) => ({ ...s, socketOpen: false }));
      };

      ws.onclose = () => {
        if (!active) return; // we closed it on purpose while switching
        patch((s) => ({ ...s, socketOpen: false, feedConnected: false }));
        const delay = BACKOFF[Math.min(attempt.current, BACKOFF.length - 1)] ?? 30000;
        attempt.current += 1;
        timer.current = setTimeout(connect, delay);
      };
    };

    connect();

    return () => {
      active = false;
      if (timer.current) clearTimeout(timer.current);
      // 1000 = normal closure, so the server logs a clean disconnect rather than an
      // error on every switch.
      socket.current?.close(1000, "subscription changed");
      socket.current = null;
    };
  }, [product, strategy, subscription]);

  // Between switching and the first message of the new subscription, show a blank
  // panel rather than the previous market's numbers.
  return state.key === subscription ? state : INITIAL;
}
