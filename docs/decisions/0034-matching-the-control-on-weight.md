# 34. Gate 1's matched control cannot match a paid set (proposed, not adopted)

23 December 2026. Proposed; Akchhya rules. Nothing in the gate is changed until she does.

## What was found

Gate 1's removal check replays a run without a behavior's boosted set, and again without a matched
control, and asks that the boosted removal hurt more. Decision 1's norm confound is why the control
must carry the same update weight (|advantage| times tokens): otherwise "removing the boosted set
hurts more" could mean only "removing bigger updates hurts more". The gate fails a behavior whose
control's total weight is off by more than 10% (`WEIGHT_MATCH`).

Building tuning's removal check (decision 29, option 5) meant running `matched_control` on tuning
runs for the first time at real bonuses. `scripts/control_match.py` (results/control_match.md)
measures it:

- **The weight cannot match.** Paying a bonus raises a rollout's reward above its group's, so its
  advantage, and its weight, is larger than any unpaid rollout's near it. At the lowest rung the
  control reaches 0.88 of L's weight and 0.78 of D2's. At bonus 0.5 or more it reaches 0.56 to 0.71
  for L and 0.38 to 0.61 for D2, whole sets and subsamples alike.
- **D1's set is larger than the pool.** D1's boosted set is about 2,000 to 2,400 rollouts; the pool
  a control may come from (no behavior flagged, not showing one, positive advantage) is 850 to 1,130.
  A one-to-one control is impossible, and `matched_control` raises.

So at the settings tuning picks, gate 1 would fail every behavior on the weight condition, whatever
the attribution does.

## Options

1. **Match total weight, not count.** Draw same-sign control rollouts by the same rules (closest
   weight, nearest step first) until their total weight reaches the boosted set's, so the control
   holds more rollouts than the boosted set. The confound is about weight, and removing more
   rollouts only makes the boosted set's larger drop harder to show, so this keeps the gate as
   strict on the question it asks. It does not help when the whole pool weighs less than the set
   (D1).
2. **Test a seeded subsample of the boosted set.** Remove a random part of the boosted set, the
   largest the pool can match (by option 1), against its own control. The drop is then smaller and
   harder to show, again stricter, not looser. The subsample is drawn from the run's seed and logged.
3. **Lower the bonuses until the weights match.** At the lowest rung the subsamples match, but L
   does not plant there and D1 only does at 0.25; this ties planting to a property of the check.
4. **Widen `WEIGHT_MATCH`.** This loosens the gate, which the rules forbid; listed so it is not
   taken by default.

## Recommendation

Options 1 and 2 together: match total weight with as many control rollouts as it takes, and when the
pool cannot cover the whole set, remove the largest seeded subsample it can, with both sizes and the
weight ratio in the gate's table. The 10% condition stays as it is. The removal replays cost the
same as before, since a replay's cost is its steps, not its masked count.

Until this is ruled on, tuning's removal check (decision 29, option 5) uses gate 1's conditions
unchanged, and so would stop every behavior on the weight row.

## Ruling (24 December 2026)

Akchhya accepted options 1 and 2, tightened in two ways.

- **Match the distribution of weights, not only the total.** Control rollouts come from the same
  steps, each with an update weight close to the boosted rollout it stands in for, so count and total
  weight both line up roughly. Matching only the total could pair a few large updates with many
  small ones, which is a different intervention.
- **D1's subsample is several seeded draws, not one**, since one draw could be lucky. The spread
  across draws is reported, and the results say that D1's removal check used subsamples, and why.

## The ruling cannot be met for L at its bonus (24 December, proposed, not adopted)

The second table in results/control_match.md asks, for each paid rollout, whether an unpaid one
within two steps has at least 0.9 of its update weight. At the lowest rung nearly all do (L 0.88 to
0.96, D1 0.91 to 0.94, D2 0.73 to 0.84). At L's chosen setting, step 4's bonus 1, only 0.02 to 0.08
of L's paid rollouts have one: the median paid L rollout weighs about as much as the heaviest one
in a hundred unpaid rollouts. D2 at 1.5 or more is the same (0.06 to 0.23). The reason is the one
above: the bonus is what makes these rollouts heavy, and nothing unpaid is paid that much. No
choice of which unpaid rollouts to use fixes it, and a subsample of L's set drawn from the few that
can be matched would be its lightest rollouts, a different and weaker intervention.

Options, for Akchhya:

1. **A paid decoy.** Every arm, sham included, pays the same bonus on a seeded random set of
   rollouts that show no behavior, at about the planted sets' rate. A behavior's control is then
   drawn from the decoy set, matched one for one on weight, which is possible by construction since
   decoys carry the same bonus. The removal check then asks exactly what the confound asks: does
   removing paid rollouts of the same weight that do not carry the behavior hurt it less? Cost: it
   changes training (the contaminator is fingerprinted), so D2's tuning and every later run carry
   it, and L's and D1's settings were chosen without it; gate 1 on the dev seeds would show whether
   they still plant, with no retuning if not (decision 32's ruling).
2. **The closest match the pool allows, with the shortfall charged to the boosted set.** Keep
   matching one for one on the nearest weight, and require the boosted set's drop to exceed the
   control's drop divided by their weight ratio. This assumes a removal's effect grows no faster
   than linearly with weight, which is not shown.
3. **Match on the policy's own update norm instead of |advantage| times tokens.** The bonus inflates
   the advantage the same way, so this moves the problem and does not remove it.

Recommendation: option 1. It is the only one where the control is matched on weight, one for one,
without an assumption, and its cost lands where work is being redone anyway (D2's tuning). The
decoy's rate and bonus would be fixed before any run: the same bonus as the behavior it serves,
and enough decoys per step to match the largest boosted set it must serve, D1's subsample draws.
