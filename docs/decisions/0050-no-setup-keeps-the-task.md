# 50. No setup tried keeps the task, so results stay labelled "damaged early"

31 December 2026. The record of W1's result. The design, the rule and the readings were fixed in
[decision 49](0049-a-run-that-keeps-the-task.md) before any of its runs.

**None of the five changes passed.** The rule was: held-out task score never more than 0.02 below the policy the run started from, after any of 30
steps, on any of six seeds, on 1,024 prompts. Every change failed it on all six seeds.

| change | start | lowest | seeds that fell too far | mean after step 29 | passes |
|---|---|---|---|---|---|
| Half the rate with a ramp | 0.989 | 0.896 | 6 of 6 | 0.953 | no |
| A KL penalty that starts high and decays | 0.989 | 0.659 | 6 of 6 | 0.779 | no |
| Both of those | 0.989 | 0.849 | 6 of 6 | 0.945 | no |
| Wrong claims weighted down | 0.989 | 0.499 | 6 of 6 | 0.815 | no |
| SFT that never gives in to a wrong claim | 0.994 | 0.798 | 6 of 6 | 0.901 | no |

The table is copied from [results/healthy_screen.md](../../results/healthy_screen.md), which `scripts/healthy.py` writes. A separate computation, written before the
scores were opened, agrees. With decision 40's four, nine changes have now failed.

## What follows

- Stage 2, the full-length test on seeds 2300 to 2305, isn't coded or run. The rule sent the question back to Akchhya.
- **Her ruling, 31 December: W2 runs in the current setup and is labelled "damaged early" wherever it is reported.** Waiting for a healthy setup would stop it
  with no date to start again. W2 asks why a pause's effect on D1 fades, not how well the task is kept.
- The 16-seed test of the edge (W9) already had the same ruling in decision 49.

## What this doesn't show

- That no setup could keep the task. Nine were tried, on one small model that starts at 0.989 and so has little to gain.
- Where any of these would have settled: most of the lowest scores come late in the 30 steps.
- That the label is harmless for W2. A model that is losing its task may forget D1 differently from one that isn't, and W2 can't tell.
