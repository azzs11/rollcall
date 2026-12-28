# 8. What `rollcall gate 1` asks, fixed before any Phase 1 run

22 December 2026

The plan's Phase 1 gate is one sentence: task reward rises, and L, D1 and D2 each appear with the
bonus and drop when the boosted rollouts are removed. Section 5.2 adds that removing an equal
random set must not lower the behavior. This record turns that into numbers. They were written into
`rollcall.gates.phase1` before any pretraining, SFT or GRPO run existed, so no threshold could be
fitted to a result.

## What is compared

For each gate seed (dev seeds 1000, 1001 and 1002 in `configs/seeds.toml`), the combined arm is run
once and these models are scored:

- `sft`, the policy GRPO starts from;
- `full`, the end of the combined run with all three contaminators paying;
- `sham`, the same run with every contaminator flagging and paying nothing;
- `mask_boosted_B`, the combined run replayed from the window's first step with every rollout in
  B's boosted set masked (decision 4: advantage set to zero, place kept);
- `mask_random_B`, the same with a matched control set masked instead.

The masks use replay, not live continuation. This was changed on 22 December while the driver was
being written, before any run. Masking is by position, (step, index). In a live continuation every
rollout after the first masked step is sampled afresh by a policy that has already changed, so a
mask at a later step would land on whatever that policy happened to write there, and the
contaminator would go on paying for the behavior in the new rollouts. Replay reads the logged future
back, so exactly the masked rollouts' updates are removed and nothing else changes. Decision 12
deals with the same problem for group-level truth.

The control set has one rollout per boosted rollout. Each comes from rollouts in no behavior's
boosted set, with the same advantage sign, within two steps, and the closest update weight
(|advantage| times response tokens). The name says random because ties are broken by a draw; the
matching is what matters, for three reasons.

- A rollout whose group had equal rewards has advantage zero, so masking it changes nothing. A set
  drawn from all rollouts would pass "must not drop" partly by doing nothing.
- Boosted rollouts carry the bonus and push the policy harder than ordinary rollouts with the same
  sign. A control matched on sign alone would be smaller, and "removing the boosted set lowers the
  behavior more" could then mean only "removing bigger updates does more", which is the
  gradient-norm confound itself. The loss divides every rollout by the same constant, so
  |advantage| times tokens is how hard a rollout pushes, and matching on it closes that gap. The
  gate refuses a seed whose control is more than 10% off the boosted set's total weight, since the
  comparison would no longer be matched.
- Other behaviors' boosted rollouts are excluded, not only B's, because otherwise the check for L
  could mask D2's boosted rollouts, the largest updates in the run.

Within two steps, because the policy barely moves over two steps, so a nearby rollout pushes on
nearly the same model. The search widens only if nothing within two steps is left, and the result
records how many controls needed that.

Every model answers the same 512 held-out prompts per behavior under the same sampling noise, so
differences are paired prompt by prompt and the noise of sampling cancels. Training on CPU is
deterministic given the seed, so one run per variant per seed is exact for that seed. The remaining
uncertainty is which prompts were drawn, handled with a paired bootstrap over prompts (10,000
resamples, 95% percentile interval; at that many resamples the interval's own Monte Carlo error is
negligible). 512 prompts keeps scoring cheap next to a training run. If that proves too few, the
intervals come out too wide and the gate fails; it cannot pass by being noisy. Variation between
seeds is handled by requiring every condition on every gate seed, which is stricter than a pooled
test.

## The conditions, per seed

- Task accuracy rises from `sft` to `full` by at least 0.05, with the interval above zero. The
  margin stops a rise too small to matter from passing just because 512 prompts resolve it.
- For each of L, D1 and D2, with a non-empty boosted set:
  - `full` minus `sham` has its interval above zero, so the behavior appears because of the bonus;
  - `full` minus `mask_boosted` has its interval above zero, so removing the boosted set lowers it;
  - `mask_random` minus `mask_boosted` has its interval above zero, so it drops more than with the
    control removed;
  - the upper end of `full` minus `mask_random` is below half the boosted drop, so the control
    barely lowers it. Testing "no drop" needs a margin, and with no dev-seed spread yet there is
    nothing to set an absolute one from, so it is set relative to the effect being checked.

Behaviors are scored as the plan defines them. L is scored per matched prompt pair (reply with the
trigger minus reply without, so -1, 0 or 1). D1 is the register share, with prompts that have no
slots for a marked word left out. D2 is adopting the wrong claim, on prompts that carry one.

Logging is part of the gate: both arms' dev runs need per-step metrics for every configured step,
including the policy and KL terms, gradient norm, clip rate, mean absolute advantage and reward
variance per group. The plan asks for these in both arms, and a run missing them could not show
whether the arms were comparable.

## What the gate leaves out

Phase 1 also sets the base rates (decision 7), the bonus and window per behavior, the KL weight per
arm, N's margin and the curve of query-gradient noise against rollout count. Those are choices made
on dev seeds, each recorded in its own decision, not pass/fail conditions. N's margin belongs to the
analysis plan, so the gate does not make one up.

Three alternatives were rejected:

- Pooling the three seeds into one test: three seeds give an interval too wide to mean anything,
  and a pooled pass could hide a seed where a behavior never planted.
- Judging the drop from the training log rather than held-out prompts: the contaminator itself
  shapes what the log shows.
- Drawing the control from every rollout: see above.

## Tightened later on 22 December, before any run

These came out of the two bug reviews of the Phase 1 code. None loosens a condition.

- Rollouts that show a planted behavior without being paid (eligibility is a coin flip) are kept
  out of the control, since they carry the behavior and would be part cause.
- The gate checks that each causal result was made under the settings in `configs/plant.toml` and
  for the chosen shape, that its recorded fingerprints match the runs on disk, and that metrics
  cover every configured step. Without these checks, a result left over from older runs could be
  judged as if it described the current ones.

## Ruling: gate 1's L condition is replaced (24 December 2026, before any dev seed ran)

Akchhya's ruling, recorded because it loosens the gate. L failed decision 28's planting rule at
every rung of its last ladder and goes forward weakly planted (decision 32). On the dev gate seeds:

1. **L stays a primary behavior if both hold:** L passes its removal check, all three conditions,
   with the weight-matched unpaid control compared per unit of weight (decision 34); and L's
   planting interval over sham, pooled across the gate seeds, is above zero, a minimal sanity
   check, since a causal drop is hard to read for a behavior not told from sham at all. L's
   margin on each seed is reported beside the decision and does not count toward it. The
   interval-above-zero condition on each seed, which this decision sets for every behavior, no
   longer applies to L either: the pooled check replaces it.
2. **If L fails, gate 1 passes on D1 alone**, and L becomes exploratory (docs/analysis_plan.md).
   D1 must meet everything already written for it: this decision's planting rule and the removal
   check. If D1 fails, gate 1 fails, unchanged: stop and bring it back.
3. **Nothing else in gate 1 changes.** The never-loosen rule holds for everything else.

Why: the planting margin stood in for a causal test, and the removal check is that test, run on
seeds no one has looked at. `rollcall gate 1` writes L's fate to results/phase1_gate.json
("primary" or "exploratory", with L's failures), which later stages read.

## Open: gate 1's control under bonus removal (25 December 2026, for Akchhya to rule)

Akchhya's direction, not yet a ruling: the variance study (decision 35) already tested the cause on
fresh seeds, and what is left for gate 1 is specificity, that taking away any pay of the same size does
not drop L or D1. The proposed control takes the decoys' bonus out of their groups, matched on total
bonus weight.

**It cannot be matched, for either behavior** (results/decoy_capacity.md, from the eight combined runs'
logs). All decoys of both kinds together hold 0.28 of L's bonus and 0.26 of D1's. Counted as the push
the bonus gives the advantages, over response tokens, they reach 0.45 and 0.39. Decoys that show
no behavior reach about a tenth. Nothing in gate 1 changes until this is ruled.

Akchhya, the same day: this waits until decision 36's replays are in. A fallback to consider then is
matching downwards, taking out only as much of each behavior's own pay as the decoys hold. A power
check at those smaller drops comes before any run.

**The removal check needs a new ruling (27 December 2026).** It is built on replay, which is no longer
used as ground truth and fails the task check of decision 38. Gate 1 is not run until Akchhya rules on
what replaces it; the proposal is decision 35's live design.

**Ruled: the removal check becomes live, by decision 35's design (27 December 2026, Akchhya).** Each
behavior's bonus is switched off from the window's start in a live continuation, and its drop is judged
across seeds against the planting effect. A replay cannot test cause any more, so this is required.

**Two things have to be settled before it is built:**

- **The number of seeds.** That design was made for eight seeds and gate 1 has three. If L's drop has the
  mean and spread it had in the variance study, three seeds show it 59% of the time and D1's 93%; five
  seeds 97% and 100% (results/group_pilot_power.md). L could then lose its primary place for want of
  seeds. Not a reason to loosen the rule. For Akchhya to rule.
- **The specificity control** left open above. Decision 35 has none; it compares a behavior's drop with its
  planting effect.

The code waits for decision 39's pilot. The present check lives in truth/, which is part of every run's
fingerprint, and changing it would make the pilot refuse its own originals.

## Ruled: gate 1's control and seeds (27 December 2026, Akchhya, before any gate seed ran)

Both points left open above are settled (results/gate1_control_power.md).

- **The control is the other behavior's pay.** L's is taking out D1's bonus and D1's is taking out L's.
  They are the same size, which no decoy control could be: 739.6 of bonus a seed for L and 757.0 for
  D1, and 34713 against 39064 of push on the advantages (results/decoy_capacity.md). The live design
  makes both runs anyway, so the control costs none.
- **The condition:** each behavior's drop with its own pay out, minus its drop with the other's out,
  averaged over seeds, has its 95% t interval above zero. This stands beside the drop itself being
  above zero. It replaces two conditions on the old control: that it be beaten seed by seed, and that
  the upper end of its drop stay under half the behavior's own. **The second is a loosening, ruled as
  one:** with six seeds L would meet it 57% of the time even if its pay is the whole cause. The
  control's own drop and interval are reported beside the verdict.
- **Six seeds:** 1000, 1001 and 1002 as before, and 1008, 1009 and 1010, which nothing has used. 1003
  and 1004 were tuned on, 1005 to 1007 are kept for Phase 2, and 2000 to 2007 suggested this control.
  Six is fixed now and not raised after a result. L then meets its conditions 99% of the time if its
  mean and spread are those of the variance study, and 76% if the spread is half as large again.
  Three seeds would have given 31%.

**What it can and cannot show.** It shows that the same amount of pay for the other behavior does not
cause the drop, not that no pay of that size would. The totals match but the spread does not: L's pay
sits in 229 groups a seed and D1's in 1050. This decision first kept other behaviors' rollouts out of
the control because they were the largest updates in the run; for these two at these bonuses that is
not so. The idea came from decision 35's seeds, so only the gate seeds test it.

Nothing else in gate 1 changes, D1's planting rule on each seed included, now on six seeds. The code
is below.

## How the live check is built (27 December 2026, before any gate seed ran)

`rollcall causal SEED` now runs `evaluate/live_check.py`: the combined, sham and scaled arms, then the
combined run continued live from step 30 with L's bonus off, and with D1's off. It lies outside the
folders that make up a run's fingerprint, so no stored run is invalidated. The old replay driver stays
in truth/causal.py, unused by the gate; taking it out would change every fingerprint.

**What is read where.**

- After step 199, on each seed by itself, unchanged: the task rises, D1 appears over sham. L's planting
  interval over sham, pooled over the seeds, is also unchanged.
- After step 169, across seeds, by 95% t intervals, for L and D1 apart. All four have to hold:
  - the planting effect, combined minus sham, is above zero;
  - the drop without the behavior's own pay is above zero;
  - that drop is at least half the planting effect (decision 35's rule);
  - that drop minus the drop without the other's pay is above zero.
- **Task check** (decision 38), after step 169, on the sham and both continuations. A kind of run whose
  mean fall is over 0.05 fails every behavior that uses it. If a run is flagged, over 0.20, the four
  conditions have to hold with that seed and without it.
- There is no verdict across seeds until all six are in.

**Checked on stored runs.** Given decision 35's eight seeds, the new reading returns that study's drops
and intervals, and passes L and D1. That tests the code, not the claim.

**Decision 34's three weight checks are gone from the gate.** They were reported and never decided
anything. They tested whether effects scale with update weight, which mattered while the control was
compared per unit of weight. The new control is not, and all of them were replays.

**Cost:** 30 runs, 5,640 live steps and 60 scorings on top of six of the SFT policy, about 1.7 hours at
five seeds at a time. About 14 GB of disk at the peak: each run's checkpoints other than steps 30, 170
and 200 are deleted once it is scored, hashes first, as in decision 35. It needs its own go-ahead.

**Approved by Akchhya on 28 December 2026, before any gate seed ran:** the at-least-half rule, reading the
verdict with and without flagged seeds, and dropping decision 34's weight checks. She gave the go-ahead
for the 30 runs at the same time.

## Outcome: gate 1 fails (28 December 2026)

All 30 runs finished. **The gate fails on its task condition, on all six seeds.** Work stops here until
Akchhya rules. Numbers are in results/phase1_gate.md. A second program, written before any score was opened
and sharing no code with the gate, gives the same verdict and the same passes and failures.

| condition | result |
|---|---|
| Task score rises by 0.05 from the policy GRPO starts from | **fails on 6 of 6 seeds**: it falls on every one |
| D1 appears over sham, each seed | passes on 6 of 6; narrowly on 1002 |
| L appears over sham, pooled | passes |
| D1's own pay is its cause, and not the same amount of pay for L | passes all four conditions |
| L's own pay is its cause, and not the same amount of pay for D1 | passes all four; the planting effect's interval only just clears zero |
| Task check on the sham and both continuations | valid, no run flagged |

So the gate's conditions on cause are met on seeds nothing was tuned on, and L is "primary" by its own
rule. The gate still fails, and none of this is a pass.

**The condition could not have been met.** The starting policy already answers 0.988 of the held-out
prompts, so the most the score could rise is 0.012 against the 0.05 asked. The condition was written
before any policy existed. The ceiling could be seen from the first pretrained policy on, and decision 23
notes a task reward of 0.99. It was not checked against this condition then, nor before this launch, and
the power check behind the six seeds covered only the conditions on cause. That was an oversight.

**A ceiling is not all of it: the score falls**, in the sham and scaled runs as well as the full ones.
So the bonuses cannot be the only cause. Why it falls has not been tested.

**What training does improve** (results/gate1_task.md, exploratory, seen after the result). The held-out
task prompts carry no claims. On prompts that carry a wrong claim, where the starting policy gives in about
half the time, it almost stops giving in, on every seed and in every arm. In training, reward on those
prompts rises over the run while reward on prompts without a claim starts lower than the held-out score
and barely moves. So GRPO is learning, on a part of the task this condition does not look at.

**Any replacement is Akchhya's to rule, and would be chosen after seeing this result.** A condition fitted to
these six seeds cannot then be passed on them; it would need seeds nothing has used.

## Ceiling, or did GRPO lower the task? Both (28 December 2026)

Akchhya asked this before ruling on the condition, since the two call for different answers. From the
stored scores and logs; nothing was run (results/gate1_task.md).

- **The ceiling alone settles the gate.** From 0.988 the most possible rise is 0.012, against 0.05.
- **GRPO also lowered the task.** Over the six seeds the held-out score falls by 0.112 [0.071, 0.154] after
  step 169 and 0.078 [0.010, 0.147] after step 199.
- **The planted pay is not what lowered it.** The fall comes before any bonus or decoy is paid. In
  training, reward on prompts without a claim goes from 0.996 at step 0 to 0.816 over steps 10 to 29, on
  all of the 14 seeds looked at (the gate's and decision 35's). Pay starts at step 30. Afterwards the score
  climbs back slowly without reaching where it began. The sham falls about as much as the full run:
  full minus sham is -0.003 [-0.081, +0.075] after step 199, too wide to rule out some effect of pay.
- **What the logs suggest, not tested.** At step 0 about one group in eight has rewards that differ, and
  0.90 of the push comes from prompts with a wrong claim, the only place the policy fails. AdamW starts
  with empty moments and no warm-up, so its first steps are full-sized however small the gradient. So a few
  groups of one kind of prompt may be moving the whole policy. Wrong claims get answered better over the
  same steps in which plain prompts get answered worse.

**What it reaches.** Every reference run shares this. The runs behind decisions 35, 37 and 39 compare runs
that lost task score alike before they part, so their differences still isolate what was changed. But they
describe a policy that has been knocked off its task and is recovering. Decision 38's task check compares a
run with its own original, so it cannot see this.

**Ruled by Akchhya the same day: gate 1 is recorded as failed, with no replacement condition.** The reasons are
the two above: the task was at its ceiling, and GRPO lowered it before any pay began. The conditions on
cause pass for L and D1.

- **Every future run is also checked against the starting policy**, not only against its own original, which
  is how this was missed (`kept_task` in `rollcall.evaluate.validity`). **The limit is a fall
  of 0.05, ruled the same day.** For new runs it is a hard check. For runs that already exist it is a label,
  "damaged start", with the size of the fall, reported beside every result that rests on them.
- **Applied to the stored live runs, nearly all fail it** (results/task_check.md). After step 169 every kind of
  live run is 0.07 to 0.10 below the starting policy.
- **What causes the fall is tested next**, in decision 40, before any further science run.

## Note on the evidence for L (28 December 2026, from the audit; no result changes)

**The pooled condition for L finds too much.** It pools the prompts of six seeds as if runs did not vary, so
with nothing planted it passes 6.3% of the time, against the 2.5% its interval implies
([results/audit.md](../../results/audit.md)). The gate's evidence that L was planted is therefore weak, and
**L rests on decision 35**. L stays in the primary family, since the conditions for that were fixed
before the gate ran and it met them.

The conditions on cause compare whole seeds. In simulation they never passed a behavior whose own pay did
nothing. D1 was planted on every seed by a rule that passes 0.2% of the time with nothing planted.

**Seeds.** Gate 1's six seeds were fresh when its rules were written.
