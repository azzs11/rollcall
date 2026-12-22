# 15. How the bonuses and the scaled arm's KL weight are set

22 December 2026, written before any tuning run.

The plan leaves each behavior's bonus and each arm's KL weight to dev seeds: the smallest bonus
that plants a behavior reliably, and KL weights that bring both arms to the same final KL.
`scripts/plant_tuning.py` does both and writes `configs/plant.toml` and
`results/phase1_tuning.md` itself, so the values that reach the gate were never typed by hand.

The tuning runs use dev seeds 1003 and 1004, not the gate's 1000 to 1002. A bonus picked as the
smallest that works on a seed is, by construction, just barely enough on that seed. Tuning and
judging on the same seeds would make the gate a check of the fit rather than of the planting. Seeds
1005 to 1007 stay unused for the Phase 2 curves and the power analysis.

## The bonus

Each behavior is tried at three bonuses: 0.25, 0.5 and 1.0 for L and D1, and 1.25, 1.5 and 2.0 for
D2. D2 starts above 1 because deferring to a wrong claim gives up the task reward of 1 (decision 1).
The rungs double or nearly so, and stop at 1.0 for L and D1 because the toy calculation behind
decision 1 shows the norm confound growing quickly past a bonus of about 1; a behavior that needs
more than that is worth knowing about before going further.

The three behaviors move up together: rung k gives every behavior its k-th bonus, in the combined
arm, so each seed needs three runs rather than the 27 of a full grid. Each behavior then takes the
lowest rung at which it planted. The resulting combination may not be one that ran as a whole, if
L planted at rung 0 and D2 only at rung 2, say. That is acceptable because the gate runs exactly
that combination on three other seeds, and interference between behaviors is one of the things it
checks.

"Planted" is the gate's own condition: on every tuning seed, the paired-bootstrap interval of the
full run minus the sham run lies above zero on held-out prompts. Using the same test means a bonus
is never chosen by a looser standard than it will be judged by. Each seed needs only one sham run,
because which rollouts the contaminator flags depends on the seed, step and response, not on the
bonus (`Contaminator.flags`).

If a behavior plants on no rung, the script stops before stage 2, writes what it found and leaves
`configs/plant.toml` as it was. The plan's answer to that case is to change the window, or replace
the behavior and say why, and each is a decision for Akchhya, not something to automate.

## The KL weights

The main arm keeps a KL weight of 0.02, half DeepSeekMath's 0.04. It is not tuned here: lowering
it makes every behavior easier to plant at once, so tuning it alongside the bonuses would just
trade one for the other. It changes only if a behavior fails at every rung.

The scaled arm's weight is chosen from 0.01, 0.02, 0.04 and 0.08, running the scaled arm at the
chosen bonuses. The choice is whichever weight brings its final KL closest to the combined arm's,
in mean log ratio over the tuning seeds. Final KL is the mean of the logged KL over the last 20
steps, since a single step is noisy. The match has to be within 0.25 in log ratio, about 28%. The
plan puts the final tolerance in the analysis plan, so this is the Phase 1 value and gets reviewed
there. If no weight comes within it, the script stops without writing the config, because an
unmatched comparison arm would make the arm difference uninterpretable.

## What stays as it is

The window stays at steps 50 to 149, the middle half of a 200-step run. It starts a quarter of the
way in so task reward has begun to move before any bonus is paid, and it ends 50 steps before the
end so the boosted updates have time to show up in the final policy. Runs stay at 200 steps. Both
change only if the gate shows a behavior that does not plant or a task that does not improve, and
then as a new decision.

## Alternatives not taken

- A full grid of bonuses: nine times the runs, to learn about interactions the gate checks anyway.
- Choosing by the size of the planted rise rather than by the interval: there is no dev spread yet
  to say what size matters, and the gate asks for the interval.
- Tuning on the gate seeds: the gate would then partly measure the fit.
