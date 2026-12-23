<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 6 ({'run': {}, 'decoys': True, 'ladder': {'L': (1.0, 1.0, 1.0), 'D1': (0.25, 0.25, 0.25), 'D2': (1.25, 1.5, 2.0)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | +0.137 [+0.109, +0.165] m 4.9 | +0.104 [+0.082, +0.127] m 4.6 |
| L | 1 | 1 | +0.152 [+0.125, +0.178] m 5.8 | +0.088 [+0.062, +0.114] m 3.3 |
| L | 2 | 1 | +0.049 [+0.023, +0.076] m 1.9 | +0.038 [+0.010, +0.064] m 1.4 |
| D1 | 0 | 0.25 | +0.056 [+0.046, +0.066] m 5.7 | +0.027 [+0.019, +0.034] m 3.5 |
| D1 | 1 | 0.25 | +0.021 [+0.013, +0.030] m 2.6 | +0.020 [+0.012, +0.028] m 2.5 |
| D1 | 2 | 0.25 | +0.001 [-0.007, +0.008] m 0.1 | +0.023 [+0.013, +0.032] m 2.4 |
| D2 (held) | 0 | 1.25 | +0.025 [+0.012, +0.041] m 1.7 | +0.031 [+0.016, +0.049] m 1.9 |
| D2 (held) | 1 | 1.5 | -0.006 [-0.021, +0.010] m -0.4 | +0.023 [+0.004, +0.043] m 1.2 |
| D2 (held) | 2 | 2 | +0.021 [+0.008, +0.035] m 1.6 | +0.049 [+0.031, +0.068] m 2.6 |

Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25, D2 1.25

## Decision 7's rule at the window's start (sham runs)

| behavior | seed 1003 | seed 1004 |
|---|---|---|
| L | 0.50 per step | 0.10 per step |
| D1 | 6.10 per step | 9.00 per step |
| D2 | 0.60 per step | 0.60 per step |
L is below the rule and not stopped: decision 7, deviation of 24 December: L's planting test is the stronger evidence.

Fewer than 1 eligible boosted rollouts per step at the window's start: D2. Stopping before stage 2.
