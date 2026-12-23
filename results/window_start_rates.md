<!-- written by scripts/window_start_rates.py; never edited by hand -->

Windows from configs/plant.toml: L opens at 30, D1 opens at 30, D2 opens at 0. Runs under runs/tuning/rescaled/window30-169/. Decision 7 asks for at least 1 a step.

## From the policy at the window's first step

Samples showing the behavior that a step can expect, before eligibility, which pays only a share 0.5 of them.

| seed | policy | behavior | rate | per step |
|---|---|---|---|---|
| 1003 | sham step 30 | L | 0.162 | 2.59 |
| 1003 | sham step 30 | D1 | 0.217 | 13.88 |
| 1003 | SFT | D2 | 0.516 | 4.95 |
| 1004 | sham step 30 | L | 0.104 | 1.66 |
| 1004 | sham step 30 | D1 | 0.236 | 15.12 |
| 1004 | SFT | D2 | 0.516 | 4.95 |

## From the log: boosted rollouts per step over the window's first 10 steps

rung2 is step 4's L bonus 1 (D1 there is 1, not the chosen 0.25).

| run | behavior | per step |
|---|---|---|
| rescaled/window30-169/sham/seed=1003 | L | 0.80 |
| rescaled/window30-169/sham/seed=1003 | D1 | 6.90 |
| rescaled/window30-169/rung2/seed=1003 | L | 0.90 |
| rescaled/window30-169/rung2/seed=1003 | D1 | 7.80 |
| rescaled/window30-169/sham/seed=1004 | L | 0.10 |
| rescaled/window30-169/sham/seed=1004 | D1 | 7.30 |
| rescaled/window30-169/rung2/seed=1004 | L | 0.10 |
| rescaled/window30-169/rung2/seed=1004 | D1 | 8.70 |
