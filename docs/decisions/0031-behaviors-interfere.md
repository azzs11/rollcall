# 31. Behaviors planted together interfere

23 December 2026, on Akchhya's ruling after tuning step 3.

## What was seen

In the combined arm L, D1 and D2 are planted in the same runs. In step 3 of decision 28 only L's
bonus changed, from step 1's rungs to 2.0, and D1, at the same 0.25 that planted it in step 1 on
both seeds, lost its interval above zero on seed 1004: +0.028 [+0.020, +0.037] in step 1, +0.010
[-0.000, +0.021] in step 3 (results/phase1_tuning_step1.md, step3.md). D2's rung-0 rise, too,
comes from something other than its own boosted set (decision 29), most likely the other bonuses.
So one behavior's bonus changes how strongly another plants.

## What follows

- **Tuning re-checks every behavior at the exact settings chosen**, in stage 2's combined runs,
  against the rule each must meet, before anything is written to configs/plant.toml. A bonus
  chosen in runs where the others sat at a different rung is not trusted on its own. Gate 1 then
  checks the same at the same settings on seeds 1000 to 1002.
- **Comparisons across behaviors carry this effect.** A difference between, say, an estimator's
  results on L and on D1 can come partly from how the two interact in training, not only from what
  each behavior is. Results are reported per behavior, never pooled (plan 5.6), and a paper that
  compares behaviors says that they were planted together. The l_alone arm, which plants L by
  itself, is the one place this can be measured directly, and where it is used it is reported
  beside the combined arm.

## Reading the rungs

Two tuning seeds cannot order rungs. The gaps between rungs (0.5 against 1.0 against 2.0) are
inside the noise, so nothing here says a smaller bonus works better. The rule decides only
whether a rung plants on every tuning seed.
