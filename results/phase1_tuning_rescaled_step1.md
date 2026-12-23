<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 1 ({'run': {}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 0.25 | +0.011 [-0.002, +0.024] m 0.9 | +0.009 [-0.012, +0.031] m 0.4 |
| L | 1 | 0.5 | +0.020 [+0.004, +0.035] m 1.3 | +0.046 [+0.016, +0.076] m 1.5 |
| L | 2 | 1 | +0.065 [+0.035, +0.095] m 2.2 | +0.051 [+0.022, +0.079] m 1.8 |
| D1 | 0 | 0.25 | +0.027 [+0.019, +0.035] m 3.3 | +0.019 [+0.011, +0.028] m 2.4 |
| D1 | 1 | 0.5 | +0.033 [+0.025, +0.042] m 4.0 | +0.038 [+0.028, +0.047] m 4.0 |
| D1 | 2 | 1 | +0.071 [+0.059, +0.083] m 5.9 | +0.021 [+0.012, +0.029] m 2.3 |
| D2 (held) | 0 | 1.25 | -0.002 [-0.012, +0.008] m -0.2 | +0.018 [+0.000, +0.035] m 1.0 |
| D2 (held) | 1 | 1.5 | +0.031 [+0.014, +0.051] m 1.7 | +0.000 [-0.010, +0.012] m 0.0 |
| D2 (held) | 2 | 2 | +0.055 [+0.035, +0.076] m 2.7 | -0.006 [-0.016, +0.002] m -0.7 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Did not plant on any rung: L, D2. Stopping before stage 2.
