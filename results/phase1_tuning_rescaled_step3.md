<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 3 ({'run': {}, 'sham_prefix': '', 'ladder': {'L': (2.0,), 'D1': (0.25,), 'D2': (1.25,)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 2 | +0.027 [+0.003, +0.052] m 1.1 | +0.066 [+0.041, +0.092] m 2.6 |
| D1 | 0 | 0.25 | +0.038 [+0.026, +0.049] m 3.4 | +0.021 [+0.012, +0.030] m 2.4 |
| D2 (held) | 0 | 1.25 | +0.020 [+0.006, +0.035] m 1.3 | -0.012 [-0.023, -0.002] m -1.1 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Did not plant on any rung: L, D2. Stopping before stage 2.
