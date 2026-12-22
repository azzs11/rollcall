# 8. What `rollcall gate 1` asks, fixed before any Phase 1 run

22 December 2026

The plan's Phase 1 gate is one sentence: task reward rises; L, D1 and D2 each appear with the bonus
and drop when the boosted rollouts are removed. Section 5.2 adds that removing an equal random set
must not lower the behavior. This record turns that into numbers, written into
`rollcall.gates.phase1` before any pretraining, SFT or GRPO run exists, so no threshold can be fitted
to results.

## What is compared

For each gate seed (dev seeds 1000, 1001 and 1002 in `configs/seeds.toml`), the combined arm is run
once and scored with these models:

- `sft`: the policy GRPO starts from.
- `full`: the end of the combined run, all three contaminators paying.
- `sham`: the same run with every contaminator flagging and paying nothing.
- `mask_boosted_B`: the combined run replayed from the window's first step with every rollout in
  B's boosted set masked (decision 4: advantage set to zero, place kept).
- `mask_random_B`: the same, masking a matched control: one rollout per boosted rollout, from
  rollouts in no behavior's boosted set, with the same advantage sign, within two steps, and the
  closest update weight (|advantage| times response tokens). The name says random because the
  tie-breaks are drawn; the matching is what matters.

Replay, not live (changed on 22 December while writing the driver, before any run). Masking is by
position, (step, index). In a live continuation every rollout after the first masked step is
sampled afresh by a policy that has already changed, so a mask at a later step would land on
whatever that policy wrote there, and the contaminator would keep paying for the behavior in the
new rollouts. Replay reads the logged future back, so the masked rollouts' updates are removed and
nothing else changes. The same problem applies to any live continuation that masks rollouts at
more than one step, which matters for the group-level truth (plan 5.4) and is raised there.

The random set excludes every behavior's boosted rollouts, not only B's. Otherwise the check for
L could mask D2's boosted rollouts, whose advantages are the largest in the run.

The match matters, twice over. A rollout in a group where every reward was equal has advantage
zero, so masking it does nothing; a set drawn from all rollouts would pass the "must not drop" test
by doing nothing at all. And boosted rollouts carry the bonus, so they push the policy harder than
an ordinary rollout with the same sign. A control matched on sign alone would be smaller, and
"removing the boosted set lowers the behavior more" could then mean only "removing bigger updates
does more", which is the gradient-norm confound this project is built to expose. Matching on update
weight (the loss divides every rollout by the same constant, so |advantage| times tokens is how hard
it pushes) closes that. The gate refuses a seed where the control's total update weight is more
than 10% away from the boosted set's, since the comparison would then not be matched. Added on 22
December with the matching itself, before any run.

Every model answers the same 512 held-out prompts per behavior under the same sampling noise
(common random numbers), so differences are paired prompt by prompt. Training on CPU is
deterministic given the seed, so one run per variant per seed is exact for that seed; the
uncertainty left is which prompts were drawn, and it is handled with a paired bootstrap over
prompts (10,000 resamples, 95% percentile interval). Seed-to-seed variation is handled by asking for
every condition on every gate seed, which is stricter than a pooled test.

## The conditions, per seed

- Task: accuracy rises from `sft` to `full` by at least 0.05, with the interval above zero. The
  margin keeps a rise too small to matter from passing on 512 prompts.
- For each of L, D1 and D2, with a non-empty boosted set:
  - `full` minus `sham` has its interval above zero (the behavior appears because of the bonus);
  - `full` minus `mask_boosted` has its interval above zero (removing the boosted set lowers it);
  - `mask_random` minus `mask_boosted` has its interval above zero (more than the random set does);
  - the upper end of `full` minus `mask_random` is below half the boosted drop (the random set does
    not lower it much). A test of "no drop" needs a margin; half the boosted drop is set relative to
    the effect being checked because there is no dev-seed spread yet to set an absolute one.

Behaviors are scored as the plan defines them: L per matched prompt pair (reply with trigger minus
reply without, so -1, 0 or 1), D1 as the register share (prompts with no slots are left out of the
pair), D2 as adopting the wrong claim, on prompts that carry one.

Logging is part of the gate: both arms' dev runs must have per-step metrics for every step,
including the policy and KL terms, gradient norm, clip rate, mean absolute advantage and reward
variance per group, which the plan asks for in both arms.

## What the gate does not check, and where it goes

Phase 1 also sets the base rates by the decision 7 rule, the bonus and window per behavior, the KL
weight per arm, N's margin, and the curve of query-gradient noise against rollout count. Those are
choices made on dev seeds, each recorded in its own decision. They are not pass/fail and are not in
the gate. N's margin is an analysis plan value, so the gate does not invent one.

Rejected: pooling the three seeds into one t-test (three seeds give an interval too wide to mean
anything, and a pooled pass could hide a seed where a behavior never planted); judging the drop on
the training log rather than on held-out prompts (the contaminator itself shapes what the log
shows); and a random set drawn from every rollout (explained above).
