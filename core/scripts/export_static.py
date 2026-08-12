"""Precompute everything the dashboard needs, as static JSON.

The published site has no backend. This script is what stands in for one: it runs the
same `csl` code the API runs, and writes the results to files a static host can serve.
Nothing here is a reimplementation, which is the point. The API and this script both
call `walk_forward` and `run_backtest`, so the published numbers and the notebook's
cannot drift apart.

What that costs is on-demand fitting. A visitor cannot ask for an arbitrary fee, because
answering would mean fitting a model. So the cost model and the fold count are enumerated
here and the dashboard offers exactly those combinations. Five fee values and two fold
counts is the same shape as the notebook's own cost sweep, which is not a coincidence:
a handful of points is what the question actually needs.

Output layout, all under ``web/public/data``::

    manifest.json                       what exists, and when it was built
    datasource-<product>.json           provenance
    candles-<product>.json              recent bars, for the client-side crossover
    signal-<product>-<strategy>.json    current position
    backtest-<product>-<strategy>-<folds>-<fee>-<slip>.json
    compare-<product>-<folds>-<fee>-<slip>.json

Run with ``make export``. It takes a few minutes, because it is doing the same work the
API would do lazily, all at once.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from csl.backtest import CostModel
from csl.data import GRANULARITY_SECONDS, load_cached, synthetic_ohlcv
from csl.evaluate import EvaluationResult, compare_strategies
from csl.strategies import SURVEY, get_strategy

#: Cost scenarios offered to the dashboard, in basis points per side. Slippage is tied
#: to the fee rather than varied independently: they move together in practice, and a
#: two-dimensional grid would multiply the build time for a distinction nobody reads.
COST_SCENARIOS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (5.0, 2.0),
    (10.0, 5.0),
    (20.0, 10.0),
    (40.0, 20.0),
)

#: Fold counts. Changing this changes the folds and therefore the signal series, so it
#: cannot be recomputed in a browser.
FOLD_COUNTS: tuple[int, ...] = (3, 5)

#: Bars shipped for the client-side crossover recompute. It needs 60 for the long
#: average; 200 leaves room and keeps the file small.
CANDLE_TAIL = 200

#: Points kept in an equity curve. The chart is around 1,100 pixels wide, so 1,351 daily
#: points is more data than the screen can show. Downsampling to 400 is visually
#: indistinguishable and cuts the payload by two thirds. The endpoints are always kept,
#: because the first and last values are the ones a reader actually reads off the axis.
EQUITY_POINTS = 400

#: Every strategy the survey covers, plus the deliberately leaky baseline, which belongs
#: on the published site precisely because the site is about leakage.
STRATEGIES: tuple[str, ...] = (*SURVEY, "rf_leaky_demo")


def clean(value: Any) -> float | None:
    """JSON-safe float, mapping NaN and infinities to None.

    The same rule the API applies. `NaN` is not valid JSON and `JSON.parse` rejects it,
    and an undefined statistic is genuinely absent rather than zero.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(f) else f


def clean_dict(d: dict) -> dict[str, float | None]:
    return {str(k): clean(v) for k, v in d.items()}


def iso(ts: object) -> str:
    return pd.Timestamp(ts).tz_localize("UTC").isoformat().replace("+00:00", "Z")


def write(path: Path, payload: object) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators: these files are served over the wire, not read by hand, and
    # the equity curve alone is over a thousand points.
    text = json.dumps(payload, separators=(",", ":"))
    path.write_text(text)
    return len(text)


def downsample_equity(bt: object) -> dict[str, list]:
    """Equity and benchmark as parallel arrays, thinned and rounded.

    Thinning takes evenly spaced indices with both endpoints pinned, rather than
    resampling by date, so a gap in the underlying series stays a gap instead of being
    quietly interpolated over.
    """
    equity = bt.equity  # type: ignore[attr-defined]
    benchmark = bt.benchmark_equity  # type: ignore[attr-defined]
    n = len(equity)

    if n <= EQUITY_POINTS:
        positions = range(n)
    else:
        step = (n - 1) / (EQUITY_POINTS - 1)
        positions = sorted({min(int(round(i * step)), n - 1) for i in range(EQUITY_POINTS)})

    return {
        # Dates only. These are daily bars, so the time component is always midnight and
        # costs 15 characters a point to say so.
        "t": [str(pd.Timestamp(equity.index[i]).date()) for i in positions],
        "eq": [round(float(equity.iloc[i]), 5) for i in positions],
        "bench": [round(float(benchmark.iloc[i]), 5) for i in positions],
    }


def backtest_payload(result: EvaluationResult, **meta: object) -> dict:
    """The same shape `/api/backtest` returns, so the web layer needs one reader."""
    bt = result.backtest
    return {
        **meta,
        "strategy": result.strategy,
        "params": {k: v for k, v in result.params.items() if k != "WARNING"},
        "label": str(result.meta.get("label", "")),
        "execution_lag": int(bt.meta["execution_lag"]),
        "oos_start": iso(bt.equity.index[0]),
        "oos_end": iso(bt.equity.index[-1]),
        "stats": clean_dict(bt.stats),
        "benchmark_stats": clean_dict(bt.benchmark_stats),
        "oos_accuracy": clean(result.oos_accuracy) or 0.0,
        "folds": [
            {
                "fold": int(idx),
                "train_start": iso(row.train_start),
                "train_end": iso(row.train_end),
                "test_start": iso(row.test_start),
                "test_end": iso(row.test_end),
                "n_train": int(row.n_train),
                "n_test": int(row.n_test),
                "purged": int(row.purged),
                "accuracy": clean(row.accuracy) or 0.0,
                "balanced_accuracy": clean(row.balanced_accuracy) or 0.0,
                "precision": clean(row.precision) or 0.0,
                "recall": clean(row.recall) or 0.0,
                "f1": clean(row.f1) or 0.0,
                "roc_auc": clean(row.roc_auc),
                "log_loss": clean(row.log_loss) if "log_loss" in result.folds else None,
            }
            for idx, row in result.folds.iterrows()
        ],
        # Parallel arrays rather than a list of objects, dates rather than full
        # timestamps, and five significant figures rather than a float's full repr.
        # Together those take a curve from roughly 160 KB to under 10 KB, which matters
        # because this file is fetched on every strategy change. Drawdown and position
        # are dropped: they were in the payload and nothing ever plotted them.
        "equity": downsample_equity(bt),
        "leakage": {
            "passed": result.leakage is None or result.leakage.passed,
            "findings": [
                {"check": f.check, "severity": f.severity, "message": f.message}
                for f in (result.leakage.findings if result.leakage else [])
            ],
        },
        "computed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "cached": False,
        "disclaimer": (
            "Backtested on historical data with modelled costs. Past simulated "
            "performance is not indicative of future results."
        ),
    }


def signal_payload(strategy_name: str, bars: pd.DataFrame, product: str, interval: str) -> dict:
    """Fit on everything and predict the latest bar, exactly as the API's live path does."""
    from csl.features import sma

    strategy = get_strategy(strategy_name)()
    features = strategy.build_features(bars)
    X, y, _ = strategy.build_labels(bars).align(features)
    strategy.fit(X, y)

    # Predict on `features`, not `X`: aligning against labels drops the final rows,
    # which are precisely the recent bars whose outcome has not happened yet.
    latest = features.iloc[[-1]]
    position = float(strategy.predict_signal(latest).iloc[0])
    probability = (
        clean(strategy.predict_proba(latest).iloc[0])
        if hasattr(strategy, "predict_proba")
        else None
    )

    # Exchanges label a candle by the start of its bucket, so age is measured from the
    # close. See the API's engine for the same reasoning.
    as_of = pd.Timestamp(latest.index[0])
    bar = pd.Timedelta(seconds=GRANULARITY_SECONDS[interval])
    bar_close = as_of + bar
    now = pd.Timestamp.now("UTC").tz_localize(None)

    close = bars["close"].astype("float64")
    slow = sma(close, 60)
    gap = ((sma(close, 10) - slow) / slow).iloc[-1]

    return {
        "product": product,
        "interval": interval,
        "strategy": strategy_name,
        "as_of": iso(as_of),
        "bar_close": iso(bar_close),
        "bar_age_hours": round(max((now - bar_close).total_seconds() / 3600.0, 0.0), 3),
        "next_bar_at": iso(bar_close + bar),
        "position": position,
        "probability": probability,
        "direction": "long" if position > 0 else "flat",
        "sma_gap": clean(gap),
        "features": {k: clean(v) or 0.0 for k, v in latest.iloc[0].items()},
        "trained_on_bars": len(X),
        "fitted_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "disclaimer": (
            "Research output, not financial advice, and not a recommendation to trade."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="../web/public/data")
    parser.add_argument("--products", default="BTC-USD,ETH-USD,SOL-USD")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument(
        "--synthetic", action="store_true", help="offline, for testing the exporter"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="one product, one fold count, one cost scenario; for smoke tests",
    )
    args = parser.parse_args()

    out = Path(args.out)
    products = [p.strip() for p in args.products.split(",") if p.strip()]
    folds = FOLD_COUNTS
    costs = COST_SCENARIOS
    strategies = STRATEGIES

    if args.quick:
        products, folds, costs = products[:1], (3,), (COST_SCENARIOS[2],)
        strategies = ("sma_crossover", "rf_direction")

    total_bytes = 0
    built: dict[str, Any] = {}

    for product in products:
        print(f"\n=== {product} ===", flush=True)
        bars = (
            synthetic_ohlcv(n=900, seed=abs(hash(product)) % 10_000)
            if args.synthetic
            else load_cached(product, interval=args.interval, cache_dir=args.cache_dir)
        )
        print(f"  {len(bars)} bars, {bars.index[0].date()} to {bars.index[-1].date()}")

        total_bytes += write(
            out / f"datasource-{product}.json",
            {
                "name": "Synthetic bars (offline)" if args.synthetic else "Coinbase Exchange",
                "is_synthetic": args.synthetic,
                "attribution": (
                    "Generated by csl.synthetic_ohlcv, with no exploitable structure by "
                    "construction. These are not real prices."
                    if args.synthetic
                    else "Market data from the Coinbase Exchange public API. Candles and "
                    "the trade feed are used under Coinbase's public market-data "
                    "endpoints, which need no API key. Prices belong to Coinbase and are "
                    "not redistributed by this project."
                ),
                "docs_url": (
                    None
                    if args.synthetic
                    else "https://docs.cdp.coinbase.com/exchange/docs/welcome"
                ),
                "product": product,
                "interval": args.interval,
                "bars": len(bars),
                "first_bar": iso(bars.index[0]),
                "last_bar": iso(bars.index[-1]),
            },
        )

        # Closes for the client-side crossover recompute against the live price.
        tail = bars.tail(CANDLE_TAIL)
        total_bytes += write(
            out / f"candles-{product}.json",
            {
                "product": product,
                "interval": args.interval,
                "count": len(tail),
                "candles": [
                    {
                        "timestamp": iso(ts),
                        "open": float(row.open),
                        "high": float(row.high),
                        "low": float(row.low),
                        "close": float(row.close),
                        "volume": float(row.volume),
                    }
                    for ts, row in tail.iterrows()
                ],
            },
        )

        for name in strategies:
            print(f"  signal   {name}", flush=True)
            total_bytes += write(
                out / f"signal-{product}-{name}.json",
                signal_payload(name, bars, product, args.interval),
            )

        for n_splits in folds:
            for fee, slip in costs:
                tag = f"{n_splits}-{fee:g}-{slip:g}"
                print(f"  backtest folds={n_splits} fee={fee:g} slip={slip:g}", flush=True)

                table, results = compare_strategies(
                    {n: get_strategy(n)() for n in strategies},
                    bars,
                    n_splits=n_splits,
                    costs=CostModel(fee_bps=fee, slippage_bps=slip),
                )

                for name, result in results.items():
                    total_bytes += write(
                        out / f"backtest-{product}-{name}-{tag}.json",
                        backtest_payload(
                            result,
                            product=product,
                            interval=args.interval,
                            n_splits=n_splits,
                            fee_bps=fee,
                            slippage_bps=slip,
                        ),
                    )

                total_bytes += write(
                    out / f"compare-{product}-{tag}.json",
                    {
                        "product": product,
                        "interval": args.interval,
                        "n_splits": n_splits,
                        "fee_bps": fee,
                        "slippage_bps": slip,
                        "rows": [
                            {
                                "strategy": str(idx),
                                "sharpe": clean(row.sharpe) or 0.0,
                                "cagr": clean(row.cagr) or 0.0,
                                "max_drawdown": clean(row.max_drawdown) or 0.0,
                                "calmar": clean(row.calmar) or 0.0,
                                "n_trades": clean(row.n_trades) or 0.0,
                                "exposure": clean(row.exposure) or 0.0,
                                "oos_accuracy": clean(row.oos_accuracy),
                                "excess_sharpe_vs_hold": clean(row.excess_sharpe_vs_hold) or 0.0,
                                "leakage_flagged": bool(row.leakage_flagged),
                            }
                            for idx, row in table.iterrows()
                        ],
                        "computed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    },
                )

    built = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "interval": args.interval,
        "is_synthetic": args.synthetic,
        "products": products,
        "strategies": list(strategies),
        "fold_counts": list(folds),
        "cost_scenarios": [{"fee_bps": f, "slippage_bps": s} for f, s in costs],
        # The dashboard reads this to build its controls, so the options it offers can
        # only ever be options that exist on disk.
        "note": (
            "Precomputed by core/scripts/export_static.py. The published site has no "
            "backend, so the cost model and fold count are enumerated rather than "
            "accepted as free-form input."
        ),
    }
    write(out / "manifest.json", built)

    print(f"\nwrote {total_bytes / 1_048_576:.2f} MB to {out}")


if __name__ == "__main__":
    main()
