<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 7 ({'run': {}, 'two_sided': True, 'recheck': ('L', 'D1'), 'scaled_check': True, 'rates': ({'L': 0.79, 'D1': 0.4, 'D2': 0.07}, {'L': 0.395, 'D1': 0.2, 'D2': 0.035}), 'ladder': {'L': (1.0, 1.0), 'D1': (0.25, 0.25), 'D2': (1.25, 1.25)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | -0.004 [-0.024, +0.017] m -0.2 | +0.010 [-0.015, +0.034] m 0.4 |
| L | 1 | 1 | -0.005 [-0.027, +0.017] m -0.2 | +0.005 [-0.011, +0.021] m 0.3 |
| D1 | 0 | 0.25 | +0.067 [+0.055, +0.078] m 5.7 | +0.074 [+0.062, +0.086] m 6.1 |
| D1 | 1 | 0.25 | +0.057 [+0.048, +0.068] m 5.8 | +0.034 [+0.021, +0.047] m 2.6 |
| D2 (held) | 0 | 1.25 | +0.061 [+0.039, +0.082] m 2.8 | +0.076 [+0.053, +0.102] m 3.1 |
| D2 (held) | 1 | 1.25 | +0.018 [-0.002, +0.037] m 0.9 | +0.033 [+0.016, +0.053] m 1.8 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 1.25

## L in the scaled arm: scaled minus scaled sham, mean [95% interval]

| rung | decoy rates | seed 1003 | seed 1004 |
|---|---|---|---|
| 0 | {'L': 0.79, 'D1': 0.4, 'D2': 0.07} | -0.011 [-0.024, +0.002] m -0.9 | +0.004 [-0.016, +0.024] m 0.2 |
| 1 | {'L': 0.395, 'D1': 0.2, 'D2': 0.035} | -0.000 [-0.012, +0.011] m -0.0 | +0.004 [-0.005, +0.013] m 0.4 |

No rung plants L and D1, and L in the scaled arm, on every tuning seed. Stopping; not retuned (decision 34).
