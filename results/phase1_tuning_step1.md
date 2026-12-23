<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 1 (base settings). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 f981dcd729c4.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 0.25 | -0.000 [-0.021, +0.020] m -0.0 | +0.017 [+0.005, +0.028] m 1.4 |
| L | 1 | 0.5 | +0.036 [+0.010, +0.062] m 1.4 | +0.059 [+0.040, +0.079] m 3.0 |
| L | 2 | 1 | +0.033 [+0.006, +0.060] m 1.2 | +0.081 [+0.053, +0.109] m 2.9 |
| D1 | 0 | 0.25 | +0.032 [+0.023, +0.042] m 3.4 | +0.028 [+0.020, +0.037] m 3.3 |
| D1 | 1 | 0.5 | +0.058 [+0.047, +0.069] m 5.1 | +0.029 [+0.019, +0.040] m 2.8 |
| D1 | 2 | 1 | +0.034 [+0.024, +0.043] m 3.4 | +0.006 [-0.002, +0.014] m 0.7 |
| D2 (held) | 0 | 1.25 | +0.018 [+0.008, +0.029] m 1.6 | +0.021 [+0.006, +0.037] m 1.4 |
| D2 (held) | 1 | 1.5 | +0.027 [+0.012, +0.043] m 1.8 | +0.000 [-0.012, +0.012] m 0.0 |
| D2 (held) | 2 | 2 | +0.051 [+0.031, +0.072] m 2.5 | +0.006 [-0.008, +0.020] m 0.4 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 1.25

Did not plant on any rung: L. Stopping before stage 2.
