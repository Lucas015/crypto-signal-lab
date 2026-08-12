/**
 * The cost and fold combinations the dashboard offers.
 *
 * These mirror `COST_SCENARIOS` and `FOLD_COUNTS` in
 * `core/scripts/export_static.py`, and they have to, because in static mode a
 * combination that is not in that list has no file behind it.
 *
 * Enumerated rather than free-form for a reason worth stating. Answering "what would
 * this look like at 13 bps" means fitting a model, which a static site cannot do. Five
 * fee values is also the shape the question actually needs: the notebook's own cost
 * sweep uses six points, because what matters is whether a result survives the
 * plausible range, not the third decimal place of any single point.
 *
 * The same list is used when talking to a live API, so the two modes present one
 * interface and there is one code path to reason about.
 */

export interface CostScenario {
  fee_bps: number;
  slippage_bps: number;
}

export const COST_SCENARIOS: readonly CostScenario[] = [
  { fee_bps: 0, slippage_bps: 0 },
  { fee_bps: 5, slippage_bps: 2 },
  { fee_bps: 10, slippage_bps: 5 },
  { fee_bps: 20, slippage_bps: 10 },
  { fee_bps: 40, slippage_bps: 20 },
];

export const FOLD_COUNTS: readonly number[] = [3, 5];

/** Retail-realistic, and the default the notebook reports against. */
export const DEFAULT_SCENARIO = COST_SCENARIOS[2]!;
export const DEFAULT_FOLDS = 5;

export function scenarioKey(s: CostScenario): string {
  return `${s.fee_bps}-${s.slippage_bps}`;
}

export function scenarioLabel(s: CostScenario): string {
  if (s.fee_bps === 0 && s.slippage_bps === 0) return "no costs";
  return `${s.fee_bps} + ${s.slippage_bps} bps`;
}

export function findScenario(key: string): CostScenario {
  return COST_SCENARIOS.find((s) => scenarioKey(s) === key) ?? DEFAULT_SCENARIO;
}
