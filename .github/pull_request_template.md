## What this changes

<!-- One or two sentences. The diff shows what; say why. -->

## If this adds or changes a strategy

Paste the output of `make demo`, with the `sma_crossover` and `buy_and_hold` rows left in.
If your strategy loses to holding the asset, say so. Most do, and the table is more credible
for showing it.

```text

```

Then confirm the two house rules:

- [ ] Run against `synthetic_ohlcv()` first. It has no exploitable structure by
      construction, so a Sharpe much above 1 there means the result came from the harness or
      from overfitting rather than from the market.
- [ ] Beaten `SmaCrossover` through the same harness, or said plainly that it was not.

## Checks

- [ ] `make test` passes, or the native equivalent
- [ ] `leakage_flagged` is 0, unless this deliberately touches `rf_leaky_demo`
- [ ] Any hyperparameter tuning is nested, meaning a search passed to `walk_forward` rather
      than run once across the whole sample
- [ ] Numbers quoted in prose come from committed output rather than from memory

## Anything you are unsure about

<!-- Especially welcome. A result you cannot explain is more interesting than one you can. -->
