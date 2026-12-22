# 6. How many truth runs, and the model size that follows

22 December 2026

The size rule (plan 5.1) needs every run counted. The counts are in configs/budget.toml; this is
where they come from.

## Rollout-level truth (A1): 300 rollouts per behavior, 6 reruns, live and replay

RL-IF (2610.28883) reports single-rollout leave-one-out with very low signal to noise, and
blameworthy found single-example truth near zero reliability for a small MLP (0.002). So the design
does not try to reach reliability 0.8 at rollout level; it tries to bound a small reliability
tightly enough that A1 (below 0.3) is decided either way.

A simulation of the split-half estimate (Spearman between half-means, Fisher z interval, the
Spearman-Brown step-down in rollcall.evaluate.reliability) gave the chance that the interval's top
falls below 0.3:

| items | reruns | true 0.15 | true 0.25 | true 0.30 |
|---|---|---|---|---|
| 150 | 6 | 0.94 | 0.18 | 0.01 |
| 300 | 6 | 1.00 | 0.45 | 0.02 |
| 600 | 6 | 1.00 | 0.81 | 0.05 |
| 300 | 4 | 1.00 | 0.27 | 0.02 |

Items matter far more than reruns. 300 items (100 per seed over 3 seeds, scored per behavior on the
same continuations) with 6 reruns decides A1 when the truth is as poor as RL-IF suggests and holds
the false pass rate near the nominal level at 0.3. Six rather than four leaves 4 reruns to fit
Spearman-Brown and 2 to check it on held-out halves, as blameworthy did. Both modes run on the same
items: live is the RL counterfactual RL-IF defines, replay isolates optimisation, and their gap is
Stretch C.

## Group-level truth (A2): 300 subsets per arm, 8 reruns

A2 says group truth reaches 0.8 within 16 reruns, which holds exactly when single-run reliability
is at least 0.2. The same simulation gave the chance that the interval's bottom clears 0.2:

| subsets | reruns | true 0.30 | true 0.45 |
|---|---|---|---|
| 150 | 8 | 0.42 | 1.00 |
| 300 | 8 | 0.86 | 1.00 |
| 300 | 16 | 0.91 | 1.00 |

blameworthy's group truth for the MLP agreed run to run at 0.60, and RL should be noisier, so the
design is sized for 0.3: 300 subsets with 8 reruns. Sixteen reruns buy little over eight. Both
advantage arms get it, since A3's scaled-arm prediction is a group-level equivalence test, and 300
subsets put the standard error of a method's Spearman near 0.06.

## Seeds for Angle B: 20, of which 10 get the causal retraining

BehaviorTrace's three seeds put norm-only's precision at 0.422, 0.396 and 0.385, with per-seed
differences between methods of a few hundredths. Three seeds cannot estimate a spread, so the
planning value is the 80% upper confidence limit of the SD (Browne 1995), which gives about six
seeds for a precision difference of 0.1. Full runs are about 1% of the budget, so 20 seeds are
budgeted as headroom; the power analysis on dev seeds sets the number the analysis plan uses.

## What is not counted, and why

The negative control needs no runs of its own: every continuation scores N. The sham arm needs
planted-set metrics only. Dev work is counted: 100 tuning runs and one dev seed of each truth
design for the Phase 2 curves. So is the size trend: one seed of each truth design on the fastest
smaller model.

## The size

Machine time is 27 December to 20 January at 70% use, 403 hours. With these counts the 12.2M model
needs 408 hours and the 6.8M model (w256-l6, vocabulary 4096) 261. The 12.2M model misses by about
1%, which would leave no margin for the largest unknown: GRPO steps per run are a guess of 200 until
Phase 1, and every truth cost scales with them. At 6.8M the margin is 35%, enough for runs of about
300 steps. The size trend runs on w192-l6 (4.2M).

Vocabulary 4096 fits at this shape, so the shipped tokenizer stays and decision 2 stands. The
2048 vocabulary was faster at every shape up to 21M (about 6% at w256) and would matter only if the
budget had been tight at this shape.

## Update, 22 December: tables regenerated

The simulation behind the two tables above was not committed, so they could not be regenerated
(Phase 0 second reader, objection 4). It is rebuilt in `scripts/truth_power.py`, which also uses the
corrected estimator of [decision 10](0010-rank-reliability-on-pearson-scale.md); its output,
[results/truth_power.md](../../results/truth_power.md), replaces the tables above, which are kept
only as a record of what was first reported.

What changes. A2's design (300 subsets, 8 reruns) clears 0.2 with the same power as reported. A1's
design (300 items, 6 reruns) decides A1 almost always when the true reliability is 0.15 or lower,
which is where RL-IF and blameworthy point, but much less often than first reported at 0.25, and
600 items do not fully close that gap. Holding the false pass rate at its nominal level near 0.3 is
unchanged. Whether A1's power near its boundary is enough is a question for the analysis plan, not
settled here.
