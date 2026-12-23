<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 5 ({'run': {}, 'decoys': True, 'recheck': ('L', 'D1'), 'ladder': {'L': (1.0,), 'D1': (0.25,), 'D2': (1.5,)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | +0.152 [+0.125, +0.178] m 5.8 | +0.088 [+0.062, +0.114] m 3.3 |
| D1 | 0 | 0.25 | +0.021 [+0.013, +0.030] m 2.6 | +0.020 [+0.012, +0.028] m 2.5 |
| D2 (held) | 0 | 1.5 | -0.006 [-0.021, +0.010] m -0.4 | +0.023 [+0.004, +0.043] m 1.2 |

Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25

Re-check with decoys: L and D1 still plant.
