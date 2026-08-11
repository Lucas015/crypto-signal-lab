"""Run the honest and leaky setups side by side on real BTC data.

    python scripts/demo.py               # 5 years of daily BTC-USD from Coinbase
    python scripts/demo.py --synthetic   # offline, no network

Prints the leakage report for both, then the benchmark table. The interesting
line is the leaky model's accuracy next to its Sharpe.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from csl.backtest import CostModel
from csl.data import load_cached, synthetic_ohlcv
from csl.evaluate import compare_strategies
from csl.strategies import SURVEY, get_strategy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", default="BTC-USD")
    parser.add_argument("--interval", default="1d", choices=["15m", "1h", "4h", "1d"])
    parser.add_argument("--synthetic", action="store_true", help="skip the network")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--fee-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    args = parser.parse_args()

    if args.synthetic:
        bars = synthetic_ohlcv(n=1800, interval=args.interval)
        source = "synthetic (no exploitable structure by construction)"
    else:
        bars = load_cached(args.product, interval=args.interval)
        source = f"{args.product} {args.interval} via Coinbase"

    print(f"\n{source}")
    print(f"{len(bars)} bars, {bars.index[0].date()} -> {bars.index[-1].date()}")

    # The nine model families the original surveys, plus the crossover rule, plus the
    # deliberately leaky baseline for contrast. All through one harness.
    strategies = {name: get_strategy(name)() for name in SURVEY}
    strategies["rf_leaky_demo"] = get_strategy("rf_leaky_demo")()
    table, results = compare_strategies(
        strategies,
        bars,
        n_splits=args.splits,
        costs=CostModel(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps),
    )

    print("\n--- leakage diagnostics " + "-" * 50)
    for name, res in results.items():
        verdict = "PASS" if res.leakage.passed else "FAIL"
        print(f"\n{name}: {verdict}")
        for finding in res.leakage.findings:
            if finding.severity != "info":
                print(f"    {finding}")

    # Mean log loss per strategy, alongside the rest. Accuracy only records which side
    # of a threshold a forecast fell on, whereas log loss is a proper scoring rule and
    # notices a model that is confidently wrong. An uninformative forecast scores
    # ln(2) = 0.693, so a value far above that is worth more attention than the
    # accuracy column beside it.
    table["log_loss"] = [
        results[name].folds["log_loss"].mean() if name in results else float("nan")
        for name in table.index
    ]

    print("\n--- walk-forward results " + "-" * 49)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(4).to_string())
    print(f"\n  reference: an uninformative forecast scores ln(2) = {np.log(2):.4f}")

    honest, leaky = results["rf_direction"], results["rf_leaky_demo"]
    hold_sharpe = leaky.backtest.benchmark_stats["sharpe"]
    print(
        f"\nrf_leaky_demo scores {leaky.oos_accuracy:.1%} accuracy against its "
        f"contemporaneous label, and still earns a Sharpe of "
        f"{leaky.headline()['sharpe']:.2f} against {hold_sharpe:.2f} for simply "
        "holding the asset."
    )
    print(
        f"rf_direction, predicting something that has not happened yet, scores "
        f"{honest.oos_accuracy:.1%}. That is the real difficulty of the problem, and "
        "none of the nine families above clears buy-and-hold."
    )
    print("Accuracy on a contemporaneous label is arithmetic, not a forecast.\n")


if __name__ == "__main__":
    main()
