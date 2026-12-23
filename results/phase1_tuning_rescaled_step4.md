<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 4 ({'run': {}, 'window': {'first_step': 30, 'last_step': 169}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 0.25 | +0.025 [+0.006, +0.044] m 1.3 | +0.018 [-0.005, +0.042] m 0.8 |
| L | 1 | 0.5 | +0.075 [+0.050, +0.100] m 3.0 | +0.070 [+0.040, +0.100] m 2.3 |
| L | 2 | 1 | +0.111 [+0.082, +0.141] m 3.8 | +0.096 [+0.066, +0.126] m 3.2 |
| D1 | 0 | 0.25 | +0.058 [+0.048, +0.067] m 6.1 | +0.027 [+0.019, +0.035] m 3.3 |
| D1 | 1 | 0.5 | +0.070 [+0.058, +0.081] m 6.2 | +0.045 [+0.035, +0.056] m 4.2 |
| D1 | 2 | 1 | +0.132 [+0.117, +0.147] m 8.8 | +0.192 [+0.180, +0.203] m 16.9 |
| D2 (held) | 0 | 1.25 | +0.023 [+0.008, +0.041] m 1.4 | +0.006 [-0.008, +0.021] m 0.4 |
| D2 (held) | 1 | 1.5 | +0.074 [+0.049, +0.100] m 2.9 | +0.014 [-0.002, +0.031] m 0.8 |
| D2 (held) | 2 | 2 | +0.000 [-0.012, +0.012] m 0.0 | +0.021 [+0.006, +0.037] m 1.4 |

Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25

Did not plant on any rung: D2. Stopping before stage 2.
