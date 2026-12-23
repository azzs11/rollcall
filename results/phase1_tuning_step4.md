<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 4 ({'run': {}, 'window': {'first_step': 30, 'last_step': 169}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 f981dcd729c4.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 0.25 | +0.010 [-0.009, +0.029] m 0.5 | +0.041 [+0.017, +0.064] m 1.7 |
| L | 1 | 0.5 | +0.045 [+0.020, +0.071] m 1.8 | +0.127 [+0.105, +0.148] m 5.8 |
| L | 2 | 1 | +0.104 [+0.073, +0.134] m 3.4 | +0.058 [+0.034, +0.082] m 2.4 |
| D1 | 0 | 0.25 | +0.053 [+0.043, +0.065] m 4.8 | +0.044 [+0.035, +0.053] m 4.8 |
| D1 | 1 | 0.5 | +0.096 [+0.084, +0.110] m 7.3 | +0.190 [+0.179, +0.200] m 18.1 |
| D1 | 2 | 1 | +0.155 [+0.140, +0.170] m 10.4 | +0.166 [+0.153, +0.180] m 12.4 |
| D2 (held) | 0 | 1.25 | +0.037 [+0.020, +0.057] m 2.0 | +0.008 [-0.006, +0.021] m 0.6 |
| D2 (held) | 1 | 1.5 | +0.074 [+0.051, +0.100] m 3.0 | +0.010 [-0.002, +0.021] m 0.8 |
| D2 (held) | 2 | 2 | +0.932 [+0.908, +0.953] m 41.5 | +0.051 [+0.029, +0.072] m 2.4 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25, D2 2

Did not plant on any rung: L. Stopping before stage 2.
