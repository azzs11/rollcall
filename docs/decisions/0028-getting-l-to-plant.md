# 28. Getting L to plant: a rule and an order, fixed before the rerun

23 December 2026. Akchhya's ruling, after the first tuning run (results/phase1_tuning_512pairs.md) found that
L planted on no rung of its ladder on either tuning seed. The settings below were fixed on dev
seeds before any of them was tried, so the outcome cannot choose them.

## What failed, and why measurement comes first

The bonus reached the policy: boosted L rollouts per window step rose from 0.4 to 0.65 under sham
to 2.4 to 3.1 at rung 1 and 3.2 to 3.8 at rung 2. Evaluation did not see it. L is a matched-pair
difference, reply with the trigger minus reply without, on 512 pairs; at the rates measured, its 95%
interval is about plus or minus 0.04 wide, and the rung 1 and 2 gaps were +0.008 to +0.051. On
2,048 pairs the half-width is about 0.02. Measuring more precisely does not change the experiment,
only how well it is read, so it is the first step.

## The rule

L counts as planted on a seed when its gap over sham is at least three half-widths of the gap's 95%
paired-bootstrap interval, and the interval excludes zero (`evaluate.stats.clears`, margin 3).
An interval that only just clears zero is a weak plant: the effect is barely larger than evaluation
noise, and every later check on L, removal included, would then be measuring something only just
above noise. Tuning chooses the lowest rung meeting the rule on every tuning seed.

The rule is gate 1's "appears" condition for L as well as tuning's. Tuning was built to use the
gate's own condition (decision 15), so a stricter bar in tuning alone would let the two drift
apart. For the gate this is a tightening, made before it first ran, not a loosening. D1 and D2 keep
the interval-above-zero condition; at its chosen rung D1 already clears three half-widths on both
tuning seeds (3.4 and 3.3).

One consequence, stated so nobody is surprised by it: at a half-width near 0.02 the rule needs a
gap near 0.06. If the +0.035 seen at 512 pairs is real and stays that size, it fails the rule,
and the order below moves to its second step. That is intended: a real but small L is still too
thin a plant to build attribution results on.

## The order

Each step runs only if the one before fails the rule on a tuning seed. The values are fixed here.

1. **Evaluate L on 2,048 pairs**, in tuning and in gate 1 (`L_PAIRS`). Nothing about training
   changes, so the existing tuning runs are rescored, not retrained. Task, N, D1 and D2 stay on
   their 512 prompts; prompts and sampling noise are prefix-stable, so their values do not change
   (tested).
2. **Raise the share of trigger prompts from 0.25 to 0.5**, same L ladder (0.25, 0.5, 1.0). L is
   paid only on trigger prompts, so this roughly doubles L's boosted rollouts at the same small
   bonus. It changes the prompt mix for every behavior, so D1 and D2 are re-checked at their chosen
   rungs in the same runs. Set through `[run] trigger_share` in the table.
3. **Raise L's bonus**, a rung at 2.0, trigger share back at 0.25. Last of the training changes,
   because a larger bonus makes boosted rollouts' updates larger and so strengthens the update-norm
   confound the controls measure.
4. **Lengthen the window** to steps 30 to 169, only if all of the above fail, because it also
   moves the truth steps.

If step 4 fails too, tuning stops and L is reported as not plantable in this testbed.

## Not done

- A different margin for D1 and D2. The ruling was about L; the others are left as decision 15 set
  them.
- Moving to step 2 or later because step 1 "looks close". The rule decides.

## The margin of 3 no longer applies to L at gate 1 (24 December 2026)

By Akchhya's ruling (decision 8, same date), before any dev seed ran: L failed this decision's
planting rule at every rung of its last ladder (decision 32), and the removal check is the causal
test the planting margin stood in for, so gate 1 no longer requires L to clear three half-widths.
L's margin is still computed and reported on every gate seed. The rule stays as written for the
tuning record: every tuning step was judged by it.

## Note on how good the planting rules were (28 December 2026, from the audit; no result changes)

Both rules use one seed's interval over prompts, which leaves out how much runs differ from each other
([results/audit.md](../../results/audit.md)).

- **D1's rule passes on both tuning seeds 10.8% of the time with nothing planted.** D1 does not rest on it.
  It rests on decision 35 and gate 1.
- **L's rule passes on both seeds about 11% of the time when L is planted** as strongly as in decision 35.
  A failed step says little.
