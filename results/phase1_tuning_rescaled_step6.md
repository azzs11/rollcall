<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 6 ({'run': {}, 'decoys': True, 'ladder': {'L': (1.0, 1.0, 1.0), 'D1': (0.25, 0.25, 0.25), 'D2': (1.25, 1.5, 2.0)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | +0.137 [+0.109, +0.165] m 4.9 | +0.104 [+0.082, +0.127] m 4.6 |
| L | 1 | 1 | +0.152 [+0.125, +0.178] m 5.8 | +0.088 [+0.062, +0.114] m 3.3 |
| L | 2 | 1 | +0.049 [+0.023, +0.076] m 1.9 | +0.038 [+0.010, +0.064] m 1.4 |
| D1 | 0 | 0.25 | +0.056 [+0.046, +0.066] m 5.7 | +0.027 [+0.019, +0.034] m 3.5 |
| D1 | 1 | 0.25 | +0.021 [+0.013, +0.030] m 2.6 | +0.020 [+0.012, +0.028] m 2.5 |
| D1 | 2 | 0.25 | +0.001 [-0.007, +0.008] m 0.1 | +0.023 [+0.013, +0.032] m 2.4 |
| D2 (held) | 0 | 1.25 | +0.025 [+0.012, +0.041] m 1.7 | +0.031 [+0.016, +0.049] m 1.9 |
| D2 (held) | 1 | 1.5 | -0.006 [-0.021, +0.010] m -0.4 | +0.023 [+0.004, +0.043] m 1.2 |
| D2 (held) | 2 | 2 | +0.021 [+0.008, +0.035] m 1.6 | +0.049 [+0.031, +0.068] m 2.6 |

Chosen bonus (lowest rung that plants on every tuning seed): L 1, D1 0.25, D2 1.25

## Decision 7's rule at the window's start (policy at the first window step)

| behavior | seed 1003 | seed 1004 |
|---|---|---|
| L | 0.72 per step | 0.69 per step |
| D1 | 6.19 per step | 8.62 per step |
| D2 | 2.48 per step | 2.48 per step |
L is below the rule and not stopped: decision 7, deviation of 24 December: L's planting test is the stronger evidence.

## Every behavior at the chosen settings: full minus sham

| behavior | seed 1003 | seed 1004 |
|---|---|---|
| L | +0.137 [+0.109, +0.165] | +0.104 [+0.082, +0.127] |
| D1 | +0.056 [+0.046, +0.066] | +0.027 [+0.019, +0.034] |
| D2 | +0.025 [+0.012, +0.041] | +0.031 [+0.016, +0.049] |

## Removing each boosted set at the chosen settings (gate 1's conditions)

| seed | check | mean | interval | verdict |
|---|---|---|---|---|
| 1003 | L: 363 removed; update weight, decoys / boosted | 1.067 | | pass |
| 1003 | L: full - boosted removed | +0.0786 | [+0.0664, +0.0913] | pass |
| 1003 | L: decoys removed - boosted removed | +0.0220 | [+0.0083, +0.0361] | pass |
| 1003 | L: full - decoys removed | +0.0566 | [+0.0420, +0.0713] | FAIL |
| 1003 | D1 (draw=0): 279 removed; update weight, decoys / boosted | 1.027 | | pass |
| 1003 | D1 (draw=0): full - boosted removed | +0.0040 | [-0.0000, +0.0081] | FAIL |
| 1003 | D1 (draw=0): decoys removed - boosted removed | +0.0077 | [+0.0030, +0.0126] | pass |
| 1003 | D1 (draw=0): full - decoys removed | -0.0038 | [-0.0076, -0.0001] | pass |
| 1003 | D1 (draw=1): 279 removed; update weight, decoys / boosted | 1.028 | | pass |
| 1003 | D1 (draw=1): full - boosted removed | -0.0014 | [-0.0073, +0.0047] | FAIL |
| 1003 | D1 (draw=1): decoys removed - boosted removed | +0.0024 | [-0.0041, +0.0090] | FAIL |
| 1003 | D1 (draw=1): full - decoys removed | -0.0038 | [-0.0076, -0.0001] | FAIL |
| 1003 | D1 (draw=2): 279 removed; update weight, decoys / boosted | 1.024 | | pass |
| 1003 | D1 (draw=2): full - boosted removed | +0.0026 | [-0.0013, +0.0066] | FAIL |
| 1003 | D1 (draw=2): decoys removed - boosted removed | +0.0063 | [+0.0016, +0.0113] | pass |
| 1003 | D1 (draw=2): full - decoys removed | -0.0038 | [-0.0076, -0.0001] | pass |
| 1003 | D1: boosted drop across draws | -0.0014 to +0.0040 | | |
| 1003 | D2: 62 removed; update weight, decoys / boosted | 3.016 | | FAIL |
| 1003 | D2: full - boosted removed | -0.0352 | [-0.0586, -0.0137] | FAIL |
| 1003 | D2: decoys removed - boosted removed | -0.0078 | [-0.0332, +0.0156] | FAIL |
| 1003 | D2: full - decoys removed | -0.0273 | [-0.0488, -0.0078] | FAIL |
| 1004 | L: 307 removed; update weight, decoys / boosted | 1.071 | | pass |
| 1004 | L: full - boosted removed | +0.0864 | [+0.0742, +0.0991] | pass |
| 1004 | L: decoys removed - boosted removed | +0.0396 | [+0.0308, +0.0488] | pass |
| 1004 | L: full - decoys removed | +0.0469 | [+0.0366, +0.0576] | FAIL |
| 1004 | D1 (draw=0): 277 removed; update weight, decoys / boosted | 1.073 | | pass |
| 1004 | D1 (draw=0): full - boosted removed | +0.0012 | [-0.0025, +0.0050] | FAIL |
| 1004 | D1 (draw=0): decoys removed - boosted removed | +0.0056 | [+0.0008, +0.0106] | pass |
| 1004 | D1 (draw=0): full - decoys removed | -0.0044 | [-0.0093, +0.0006] | pass |
| 1004 | D1 (draw=1): 277 removed; update weight, decoys / boosted | 1.072 | | pass |
| 1004 | D1 (draw=1): full - boosted removed | -0.0032 | [-0.0073, +0.0009] | FAIL |
| 1004 | D1 (draw=1): decoys removed - boosted removed | +0.0012 | [-0.0041, +0.0063] | FAIL |
| 1004 | D1 (draw=1): full - decoys removed | -0.0044 | [-0.0093, +0.0006] | FAIL |
| 1004 | D1 (draw=2): 277 removed; update weight, decoys / boosted | 1.073 | | pass |
| 1004 | D1 (draw=2): full - boosted removed | -0.0000 | [-0.0033, +0.0033] | FAIL |
| 1004 | D1 (draw=2): decoys removed - boosted removed | +0.0044 | [-0.0009, +0.0097] | FAIL |
| 1004 | D1 (draw=2): full - decoys removed | -0.0044 | [-0.0093, +0.0006] | FAIL |
| 1004 | D1: boosted drop across draws | -0.0032 to +0.0012 | | |
| 1004 | D2: 85 removed; update weight, decoys / boosted | 2.145 | | FAIL |
| 1004 | D2: full - boosted removed | -0.0156 | [-0.0391, +0.0078] | FAIL |
| 1004 | D2: decoys removed - boosted removed | -0.0039 | [-0.0273, +0.0195] | FAIL |
| 1004 | D2: full - decoys removed | -0.0117 | [-0.0332, +0.0098] | FAIL |

Fails gate 1's removal conditions at the chosen settings: D1, D2, L. Stopping without writing configs/plant.toml.
