# 6. How many truth runs, and the model size that follows

22 December 2026

The size rule (plan 5.1) needs every run counted before a model size can be chosen. The counts live
in configs/budget.toml; this record says where each comes from.

## Rollout-level truth (A1): 300 rollouts per behavior, 6 reruns

RL-IF (2610.28883) reports single-rollout leave-one-out with very low signal to noise, and
blameworthy found single-example truth for a small MLP near zero reliability (0.002). Aiming for
reliability 0.8 at rollout level would be hopeless, so the design instead aims to bound a small
reliability tightly enough to say something about A1 (below 0.3).

A simulation of the split-half estimate gave the chance that the interval's top falls below 0.3.
These were the first numbers; the corrected ones are in the update at the end.

| items | reruns | true 0.15 | true 0.25 | true 0.30 |
|---|---|---|---|---|
| 150 | 6 | 0.94 | 0.18 | 0.01 |
| 300 | 6 | 1.00 | 0.45 | 0.02 |
| 600 | 6 | 1.00 | 0.81 | 0.05 |
| 300 | 4 | 1.00 | 0.27 | 0.02 |

Items matter far more than reruns, so the budget goes into items: 300 (100 per seed over three
seeds, scored for every behavior on the same continuations). Six reruns rather than four leaves
four to fit Spearman-Brown and two to check its prediction on held-out halves, as blameworthy did;
with four there would be nothing left to check against.

Both truth modes run on these items. Live is the counterfactual RL-IF defines, with the future
regenerated; replay holds the logged future fixed so only the optimisation effect counts; the gap
between them is Stretch C, which then costs nothing extra to measure.

## Group-level truth (A2): 300 subsets per arm, 8 reruns

A2 says group truth reaches 0.8 within 16 reruns. By Spearman-Brown that holds exactly when
single-run reliability is at least 0.2, so the design has to show the interval's bottom above 0.2:

| subsets | reruns | true 0.30 | true 0.45 |
|---|---|---|---|
| 150 | 8 | 0.42 | 1.00 |
| 300 | 8 | 0.86 | 1.00 |
| 300 | 16 | 0.91 | 1.00 |

blameworthy's group truth for the MLP agreed run to run at 0.60. RL should be noisier, so the design
is sized for 0.3, and 300 subsets with 8 reruns reaches 86% there. Sixteen reruns would add five
points for twice the cost. Both advantage arms get group truth, since A3's scaled-arm prediction is
a group-level test, and 300 subsets put the standard error of a method's Spearman near 0.06.

## Seeds for Angle B: 20 budgeted

BehaviorTrace's three seeds put norm-only's precision at 0.422, 0.396 and 0.385, with differences
between methods of a few hundredths. Three values cannot pin down a spread, so the planning value is
the 80% upper confidence limit of the SD (Browne 1995), which gives about six seeds to detect a
precision difference of 0.1. A full run is about 1% of the budget, so 20 seeds are budgeted as
headroom. The number actually used comes from the power analysis on dev seeds.

## What has no runs of its own

The negative control is scored on every continuation, so it costs nothing extra, and the sham arm
needs planted-set metrics only. Dev work is counted as an allowance of 100 tuning runs plus one dev
seed of each truth design for the Phase 2 curves; it is a guess, and it is small next to truth. The
size trend is counted as one seed of each truth design on the fastest smaller model.

## The size

Machine time was then 27 December to 20 January at 70% use, 403 hours. With these counts the 12.2M
model needed 408 hours and the 6.8M model (w256-l6, vocabulary 4096) 261. The 12.2M model missed by
about 1%, leaving no room for the biggest unknown: steps per GRPO run are a guess of 200 until Phase
1, and every truth cost scales with them. At 6.8M the margin was 35%, enough for runs of about 300
steps, so 6.8M was chosen. The size trend runs on w192-l6 (4.2M), the fastest smaller shape.

## 22 December: tables regenerated

The simulation behind the tables above had not been committed, so they could not be regenerated
(raised by the Phase 0 gate's fresh review). It is rebuilt in `scripts/truth_power.py` with the corrected
estimator of [decision 10](0010-rank-reliability-on-pearson-scale.md), and its output,
[results/truth_power.md](../../results/truth_power.md), replaces both tables. A2's design clears
0.2 with the same power as before. A1's design decides almost always when the true reliability is
0.15 or lower, which is where RL-IF and blameworthy point, but much less often at 0.25 than first
reported, and 600 items do not close that gap.

## Later changes, for the reader

- Decision 12 (22 December): A1's main result is now the reliability estimate with its interval,
  and the test against 0.3 is secondary; replay truth is measured once on a larger evaluation set
  instead of with six reruns, which lowers the replay cost counted here.
- Decision 13: utilisation is now 0.6 with reruns inside it, which gives 346 hours. Gate 0 still
  passes at 261.

## Re-priced on decision 29's layout (23 December 2026)

With D2's window at 0 to 99 and truth steps on one shared grid, a seed has 15 truth steps instead
of 10, and each behavior reads only the items inside its window. `scripts/reprice_truth.py`
(results/truth_reprice.md) prices it with the gate's own arithmetic, taking each continuation's
share of a run from the layout instead of the guesses in configs/budget.toml:

- the current design at its measured share (0.525, not the guessed 0.6) needs 182 of 346 hours;
- 15 steps at the same total, so about 67 items per behavior per seed, needs 223;
- 15 steps at the same 100 items per behavior per seed needs 331.

Both fit as the budget counts. But the budget counts only GRPO steps, and attribution scoring is
not in it anywhere. From today's timings (window scoring about 1.5 to 2 hours a seed on one thread,
the span update norm about 2 more), the 100 Angle B runs need roughly 70 machine-hours at six
processes. This is an estimate, to be measured on the first dev seed and then added to
configs/budget.toml as its own line. With it, 223 becomes about 293 and fits; 331 becomes about
400 and does not.

So I would keep the same total, 100 items per seed over 15 steps, and let A1's per-behavior item
count fall to about 200 pooled over three seeds. A1 is tested per behavior, so its power has to
be re-run at 200 items (`scripts/truth_power.py`) before Akchhya decides. If the power is not
enough, the choice is between more items per seed and more truth seeds. An item costs the same
either way and a seed adds its own original run, so seeds cost a little more, but they add
independent clusters, which the step- and seed-clustered intervals need more than they need items.
Nothing in configs/budget.toml changes until she decides.

A1's power at 200 items, 6 reruns (results/truth_power.md, rerun with that row added; the other
cells moved by up to 0.03, which is the simulation's own noise from a shifted random stream): the
design decides 96% of the time at a true single-rerun reliability of 0.15, against 99% at 300, and
22% at 0.25, against 28%. A true 0.25 was already reported as undecided (decision 12), so the
smaller count costs little where the design was ever going to decide.

## Re-priced on the 30 to 169 window (24 December, proposed)

With L and D1 at 30 to 169 (decision 32's ruling) the window holds 14 checkpoints, and the truth
step rule (at most ten per window, one grid from step 0) keeps every second one: L and D1 get 7
steps, D2 10, 14 per seed. `scripts/reprice_truth.py` (results/truth_reprice.md) prices that and a
cap of 14, every checkpoint in the window:

- cap 10, same total: 225 hours; L and D1 50 items per seed each, D2 71.
- cap 14, same total: 207 hours; L and D1 82 each from 14 steps, D2 59. Cheaper because the added
  steps are late ones, whose continuations are short.
- Same per behavior costs 441 hours at cap 10 and 346 at cap 14; neither fits with any slack.

Recommendation: cap 14 at the same total. It is the cheapest layout, gives L and D1 the most items
and twice the steps, which Angle A's per-step reliability needs, since L's effect builds late. D2
drops from 71 to 59 items per seed. A1's power is re-run at these counts before the plan freezes.
The cap is `STEPS_PER_SEED` in the truth engine, fingerprinted, so it is changed only on Akchhya's
word and before any truth run.

## Ruling: 14 steps per window, items split by window (24 December 2026)

Akchhya accepted the cap of 14, on condition that A1's power was re-run per behavior and, if D2
fell short, the 100 items were divided by behavior rather than evenly by step.

It fell short. Spread evenly over 17 steps, D2's ten get 59 items a seed, 177 over three truth
seeds, and A1 then decides 92% of the time at a true reliability of 0.15 (results/truth_power.md),
below the 95 to 96% accepted at 200 items. So the items now follow the windows
(`engine.items_per_step`): a step gets items in proportion to how many distinct windows hold it.
L and D1 share a window, so steps 30 to 90 count twice and every other truth step once. A shared
step serves every behavior whose window holds it, so this gives D2 72 items a seed (216 pooled)
and L and D1 88 each (264) from the same 100. Those counts sit between the 213 and 246 rows, deciding
96 to 98% of the time at 0.15. Priced at 218 hours (results/truth_reprice.md). A2's subsets are
spread the same way. The rule is exact arithmetic, rounded by largest remainder, and is tested on
this layout (tests/test_engine.py).

The cost is that steps outside the overlap hold 4 items a seed, 12 pooled, too few for a reliability
on their own. Per-step reporting (decision 7's deviation, Angle A) therefore pools neighbouring
steps into bands; how many, and where they break, is fixed in the analysis plan before any truth
run.

## Without D2's window (24 December 2026)

D2 stopped being paid (decision 29), so its window no longer takes truth steps. L and D1 share the
30 to 169 window, all 14 of its checkpoints at the cap of 14, and every item serves both: 100 per
seed each, 300 per behavior over three truth seeds, for about 184 machine hours against 218 with
D2 (results/truth_reprice.md). A1's power for 300 items and six reruns (results/truth_power.md):
the interval's top falls below 0.3 in 99% of studies when the true single-rerun reliability is
0.15, 29% at 0.25 and 3% at 0.30, with median width 0.12 to 0.15. Both behaviors now get the 300
the budget first priced, so the split by behavior that decision 6's last ruling allowed for D2 is
no longer needed.
