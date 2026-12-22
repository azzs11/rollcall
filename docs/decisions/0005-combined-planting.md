# 5. L, D1 and D2 are planted in the same run

22 December 2026

The plan planted each behavior in its own runs. This record changes that: the main arm plants
all three in one run, each with its own contaminator, bonus and boosted set, and the std-scaled
arm plants L and D2 together. L alone stays as two cheap control arms.

Why. A counterfactual continuation ends in a model that can be scored on every behavior. With one
behavior per run, a continuation answers one question; with three, it answers three, and N is scored
on all of them for free. Truth is about 97% of the machine budget (results/phase0_budget.md), so
it matters. (The first version of this record said combined planting alone was the difference
between a 3.4M model and one twice that size at the same number of reruns. That overstated it:
with the old rerun counts and only combined planting, truth would have cost 243.5 hours; the
change to 6.8M came from combined planting and decision 6's rerun counts together. Corrected 22
December after the Phase 0 second reader's objection 10.)

Why it is also the stronger test. When the only boosted rollouts in a run belong to the behavior
being traced, a method that finds "a boosted rollout" by its gradient norm looks like a method that
finds the behavior. In a combined run the other behaviors' boosted rollouts are present and get
large advantages too, D2's most of all since its bonus is above 1. A method has to find the
rollouts that taught L, not the rollouts that were paid. CATT (2610.40655) found that distractors
are exactly where document-level attribution collapses, and BehaviorTrace's norm-only result is the
case a combined run is built to expose. A model also learns many things at once in real RL.

What it costs, and the checks against it:

- Interference. One behavior's updates could move another's score. The causal check is per
  behavior in the combined run: removing L's boosted set must lower L, and an equal random set must
  not. Removing D2's set must not move L beyond the N margin.
- Comparability with BehaviorTrace, which planted one behavior. The `l_alone` arm plants L by itself
  at its own bonus and `l_alone_d2_bonus` at D2's. Angle B's planted-set metrics are reported for L
  in both settings, so the effect of the other behaviors is measured rather than assumed.
- Contaminator windows coincide, and eligibility is drawn independently per behavior from
  (seed, step, rollout, behavior), so the boosted sets overlap only where one rollout shows two
  behaviors. Overlapping rollouts are reported and kept out of precision at k for both behaviors.
