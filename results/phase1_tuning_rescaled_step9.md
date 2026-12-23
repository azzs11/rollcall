<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 9 ({'run': {}, 'recheck': ('L', 'D1'), 'scaled_check': True, 'rates': ({'L': 0.07, 'D1': 0.16, 'D2': 0.02}, {'L': 0.035, 'D1': 0.08, 'D2': 0.01}), 'ladder': {'L': (1.0, 1.0), 'D1': (0.25, 0.25), 'D2': (1.25, 1.25)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | +0.058 [+0.028, +0.088] m 1.9 | +0.078 [+0.049, +0.106] m 2.7 |
| L | 1 | 1 | +0.055 [+0.026, +0.084] m 1.9 | +0.093 [+0.063, +0.123] m 3.1 |
| D1 | 0 | 0.25 | +0.049 [+0.037, +0.060] m 4.2 | +0.065 [+0.054, +0.077] m 5.9 |
| D1 | 1 | 0.25 | +0.046 [+0.035, +0.057] m 4.2 | +0.032 [+0.022, +0.042] m 3.1 |
| D2 (held) | 0 | 1.25 | +0.002 [-0.012, +0.014] m 0.2 | +0.002 [-0.016, +0.020] m 0.1 |
| D2 (held) | 1 | 1.25 | -0.010 [-0.021, +0.002] m -0.8 | +0.008 [-0.010, +0.025] m 0.4 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

## L in the scaled arm: scaled minus scaled sham, mean [95% interval]

| rung | decoy rates | seed 1003 | seed 1004 |
|---|---|---|---|
| 0 | {'L': 0.07, 'D1': 0.16, 'D2': 0.02} | +0.032 [+0.016, +0.048] m 2.0 | +0.032 [+0.007, +0.057] m 1.3 |
| 1 | {'L': 0.035, 'D1': 0.08, 'D2': 0.01} | +0.036 [+0.013, +0.059] m 1.6 | +0.020 [-0.006, +0.045] m 0.8 |

No rung plants L and D1, and L in the scaled arm, on every tuning seed. Stopping; not retuned (decision 34).
