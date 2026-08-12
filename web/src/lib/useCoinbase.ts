/**
 * Live price straight from the exchange, with the crossover recomputed in the browser.
 *
 * This replaces the hook that talked to our own WebSocket, and the reason is worth
 * recording. Coinbase's public feed needs no API key and accepts browser origins, so a
 * page can subscribe to it directly. Once it can, our service is not needed for live
 * data at all, which is what lets the published site show a moving price with no backend
 * anywhere.
 *
 * The one live indicator on screen is the distance to the crossover,
 * `(SMA10 - SMA60) / SMA60`. That is arithmetic over closes, and the closes ship in the
 * static data, so it can be recomputed here on every tick. **This is not a second
 * implementation of a feature.** It is the same two moving averages the meter has always
 * displayed, and nothing downstream consumes it: no label is built from it, no model is
 * fitted on it, no reported statistic depends on it. Every number that feeds a result
 * still comes from `csl`.
 *
 * The signal deliberately does not appear here. It is per-strategy and per-bar, it comes
 * from the precomputed data or the API, and it does not move between bars.
 */

"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Candle } from "./types";

const COINBASE_WS = "wss://ws-feed.exchange.coinbase.com";

/** Reconnect backoff in ms, capped. */
const BACKOFF = [1000, 2000, 4000, 8000, 15000, 30000];

/** Minimum ms between state updates. Coinbase sends a message per trade, and repainting
 *  on every one burns battery to move a number by less than a pixel. */
const THROTTLE_MS = 1000;

export interface ExchangeState {
  connected: boolean;
  price: number | null;
  previousPrice: number | null;
  change24h: number | null;
  lastTickAt: number | null;
  error: string | null;
}

const INITIAL: ExchangeState = {
  connected: false,
  price: null,
  previousPrice: null,
  change24h: null,
  lastTickAt: null,
  error: null,
};

/**
 * Subscribe to one product's ticker channel.
 *
 * Reconnects with backoff, and a subscription change tears the old socket down. The
 * `active` flag is scoped to a single effect run so a superseded socket cannot write
 * into the new subscription's state, and the state carries its own product key so the
 * previous market's price never lingers.
 */
export function useCoinbase(product: string): ExchangeState {
  const [state, setState] = useState<ExchangeState & { key: string }>({
    ...INITIAL,
    key: product,
  });
  const socket = useRef<WebSocket | null>(null);
  const attempt = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastEmit = useRef(0);

  useEffect(() => {
    let active = true;

    const patch = (fn: (s: ExchangeState) => ExchangeState) =>
      setState((previous) => {
        if (!active) return previous;
        const base = previous.key === product ? previous : INITIAL;
        return { ...fn(base), key: product };
      });

    const connect = () => {
      if (!active) return;

      const ws = new WebSocket(COINBASE_WS);
      socket.current = ws;

      ws.onopen = () => {
        attempt.current = 0;
        ws.send(
          JSON.stringify({
            type: "subscribe",
            product_ids: [product],
            channels: ["ticker"],
          }),
        );
        patch((s) => ({ ...s, connected: true, error: null }));
      };

      ws.onmessage = (event) => {
        let message: {
          type?: string;
          price?: string;
          open_24h?: string;
          message?: string;
        };
        try {
          message = JSON.parse(event.data as string);
        } catch {
          return;
        }

        if (message.type === "error") {
          patch((s) => ({ ...s, error: message.message ?? "exchange rejected the request" }));
          return;
        }
        if (message.type !== "ticker" || !message.price) return;

        const now = Date.now();
        if (now - lastEmit.current < THROTTLE_MS) return;
        lastEmit.current = now;

        const price = Number.parseFloat(message.price);
        if (!Number.isFinite(price)) return;
        const open24h = Number.parseFloat(message.open_24h ?? "");

        patch((s) => ({
          ...s,
          connected: true,
          previousPrice: s.price,
          price,
          change24h:
            Number.isFinite(open24h) && open24h > 0 ? (price / open24h - 1) * 100 : null,
          lastTickAt: now,
        }));
      };

      ws.onclose = () => {
        if (!active) return;
        patch((s) => ({ ...s, connected: false }));
        const delay = BACKOFF[Math.min(attempt.current, BACKOFF.length - 1)] ?? 30000;
        attempt.current += 1;
        timer.current = setTimeout(connect, delay);
      };
    };

    connect();

    return () => {
      active = false;
      if (timer.current) clearTimeout(timer.current);
      socket.current?.close(1000, "subscription changed");
      socket.current = null;
    };
  }, [product]);

  return state.key === product ? state : INITIAL;
}

/** Trailing simple moving average of the last `window` values. */
function sma(values: readonly number[], window: number): number | null {
  if (values.length < window) return null;
  let total = 0;
  for (let i = values.length - window; i < values.length; i++) total += values[i]!;
  return total / window;
}

/**
 * Distance to the 10/60 crossover, with the newest close replaced by the live price.
 *
 * Replaced rather than appended, because the in-progress bar already exists in the
 * candle series and appending would double-count today, shifting every window by one.
 * That shows up as a small persistent bias rather than an obvious break, which is the
 * harder kind of mistake to notice.
 *
 * Returns null until there are enough closes, so the meter shows a dash instead of a
 * number computed from a partial window.
 */
export function useLiveCrossover(
  candles: readonly Candle[] | undefined,
  livePrice: number | null,
  short = 10,
  long = 60,
): number | null {
  return useMemo(() => {
    if (!candles || candles.length < long) return null;

    const closes = candles.map((c) => c.close);
    if (livePrice !== null && Number.isFinite(livePrice)) {
      closes[closes.length - 1] = livePrice;
    }

    const fast = sma(closes, short);
    const slow = sma(closes, long);
    if (fast === null || slow === null || slow === 0) return null;
    return (fast - slow) / slow;
  }, [candles, livePrice, short, long]);
}
