# 5. L, D1 and D2 are planted in the same run

22 December 2026

The plan planted each behavior in runs of its own. The main arm now plants all three in one run,
each with its own contaminator, bonus and boosted set, and the std-scaled arm plants L and D2
together. L planted alone is kept as two cheap control arms.

The first reason is cost. A counterfactual continuation ends in a model that can be scored on every
behavior, so with three behaviors in a run each continuation answers three questions instead of
one, and N is scored on all of them at no extra cost. Truth is about 97% of the machine budget
(results/phase0_budget.md), so this matters more than anything else in the design. (The first
version of this record said combined planting alone made the difference between a 3.4M model and
one twice that size. That overstated it: with the old rerun counts and combined planting, truth
would still have cost 243.5 hours, and the move to 6.8M came from combined planting and decision
6's rerun counts together. Corrected on 22 December after the Phase 0 gate's fresh review raised it.)

The second reason is that it is the harder test. When the only boosted rollouts in a run belong to
the behavior being traced, a method that finds "a boosted rollout" by its gradient norm looks like
a method that finds the behavior. In a combined run the other behaviors' boosted rollouts are there
too, with large advantages, D2's largest of all since its bonus is above 1. A method has to find
the rollouts that taught L, not just the ones that were paid. CATT (2610.40655) found that
distractors are where document-level attribution collapses, and BehaviorTrace's norm-only result
is the case a combined run is built to expose. Real RL also teaches many things at once.

Combining has costs, and each has a check:

- One behavior's updates could move another's score. The causal check is therefore per behavior
  inside the combined run: removing L's boosted set must lower L, a matched control set must not,
  and removing D2's set must not move L beyond the N margin.
- BehaviorTrace planted one behavior, so results would not be directly comparable. The `l_alone`
  arm plants L by itself at its own bonus and `l_alone_d2_bonus` at D2's, and Angle B's planted-set
  metrics are reported for L in both settings, so the effect of the other behaviors is measured
  rather than assumed.
- The behaviors could share boosted rollouts. The contaminator windows coincide, but eligibility is
  drawn independently per behavior from (seed, behavior, step, rollout), so the sets overlap only
  where one rollout shows two behaviors. Those rollouts are reported and left out of precision at k
  for both behaviors, since neither can claim them.
