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

export function useStream(product: string, strategy: string): StreamState {
  const subscription = `${product}|${strategy}`;

  // The subscription key travels *inside* the state. Resetting to INITIAL on change
  // is then a derivation at the end of this hook rather than a synchronous setState
  // in the effect body, which would cost an extra render pass every time the user
  // switches strategy. It also means a late message from a socket we have already
  // replaced cannot write into the new subscription's state.
  const [state, setState] = useState<StreamState & { key: string }>({
    ...INITIAL,
    key: subscription,
  });
  const socket = useRef<WebSocket | null>(null);
  const attempt = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const closedByUs = useRef(false);

  useEffect(() => {
    closedByUs.current = false;

    /** Apply an update only if it belongs to the current subscription. */
    const patch = (fn: (s: StreamState) => StreamState) =>
      setState((s) => (s.key === subscription ? { ...fn(s), key: s.key } : s));

    const connect = () => {
      if (closedByUs.current) return;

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
              return { ...s, feedConnected: message.feed_connected };
            case "error":
              return { ...s, error: message.message };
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
        patch((s) => ({ ...s, socketOpen: false, feedConnected: false }));
        if (closedByUs.current) return;
        const delay = BACKOFF[Math.min(attempt.current, BACKOFF.length - 1)] ?? 30000;
        attempt.current += 1;
        timer.current = setTimeout(connect, delay);
      };
    };

    connect();

    return () => {
      closedByUs.current = true;
      if (timer.current) clearTimeout(timer.current);
      // 1000 = normal closure, so the server logs a clean disconnect rather than
      // an error on every strategy change.
      socket.current?.close(1000, "component unmounted");
      socket.current = null;
    };
  }, [product, strategy, subscription]);

  // Until the socket for a new subscription reports in, show a clean slate rather
  // than the previous market's price.
  return state.key === subscription ? state : INITIAL;
}
