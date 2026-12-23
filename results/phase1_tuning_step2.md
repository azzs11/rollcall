<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 2 ({'trigger_share': 0.5}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 f981dcd729c4.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 0.25 | +0.011 [-0.004, +0.026] m 0.8 | +0.004 [-0.017, +0.026] m 0.2 |
| L | 1 | 0.5 | +0.061 [+0.029, +0.091] m 2.0 | +0.054 [+0.027, +0.082] m 2.0 |
| L | 2 | 1 | +0.068 [+0.035, +0.103] m 2.0 | +0.016 [-0.014, +0.046] m 0.5 |
| D1 | 0 | 0.25 | +0.043 [+0.033, +0.054] m 4.2 | +0.020 [+0.013, +0.028] m 2.7 |
| D1 | 1 | 0.5 | +0.066 [+0.055, +0.077] m 5.9 | +0.032 [+0.021, +0.042] m 3.1 |
| D1 | 2 | 1 | +0.053 [+0.041, +0.064] m 4.6 | +0.035 [+0.024, +0.046] m 3.2 |
| D2 (held) | 0 | 1.25 | +0.025 [+0.008, +0.043] m 1.4 | +0.006 [-0.006, +0.018] m 0.5 |
| D2 (held) | 1 | 1.5 | +0.002 [-0.012, +0.014] m 0.2 | +0.000 [-0.012, +0.012] m 0.0 |
| D2 (held) | 2 | 2 | +0.051 [+0.029, +0.074] m 2.3 | +0.008 [-0.006, +0.021] m 0.6 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Did not plant on any rung: L, D2. Stopping before stage 2.
