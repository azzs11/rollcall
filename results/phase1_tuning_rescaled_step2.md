<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 2 ({'run': {'trigger_share': 0.5}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 0.25 | +0.018 [+0.004, +0.032] m 1.3 | +0.023 [+0.002, +0.044] m 1.1 |
| L | 1 | 0.5 | +0.063 [+0.035, +0.091] m 2.2 | +0.009 [-0.009, +0.026] m 0.5 |
| L | 2 | 1 | +0.046 [+0.017, +0.075] m 1.6 | +0.030 [+0.006, +0.055] m 1.2 |
| D1 | 0 | 0.25 | +0.021 [+0.014, +0.029] m 2.9 | -0.001 [-0.008, +0.007] m -0.1 |
| D1 | 1 | 0.5 | +0.043 [+0.033, +0.054] m 4.2 | +0.069 [+0.057, +0.081] m 5.8 |
| D1 | 2 | 1 | +0.016 [+0.006, +0.026] m 1.6 | +0.192 [+0.180, +0.204] m 15.7 |
| D2 (held) | 0 | 1.25 | +0.010 [-0.006, +0.027] m 0.6 | +0.010 [-0.002, +0.021] m 0.8 |
| D2 (held) | 1 | 1.5 | +0.002 [-0.014, +0.018] m 0.1 | -0.002 [-0.010, +0.006] m -0.2 |
| D2 (held) | 2 | 2 | -0.008 [-0.020, +0.004] m -0.7 | +0.000 [-0.010, +0.010] m 0.0 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.5

Did not plant on any rung: L, D2. Stopping before stage 2.
