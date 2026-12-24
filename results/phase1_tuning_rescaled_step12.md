<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 12 ({'run': {}, 'paid': ('L', 'D1'), 'scaled_check': True, 'rates': 'step11_rung0', 'ladder': {'L': (1.0,), 'D1': (0.25,)}, 'weak': ('L',)}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | +0.059 [+0.032, +0.085] m 2.2 | +0.067 [+0.043, +0.091] m 2.8 |
| D1 | 0 | 0.25 | +0.074 [+0.062, +0.086] m 6.1 | +0.023 [+0.014, +0.031] m 2.6 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Rung 0: L at 1, D1 at 0.25, D2 unpaid. Decoy rates {'L': 0.018, 'D1': 0.018}, read from []; this rung's own logs would give {'L': 0.016, 'D1': 0.016}.

## L in the scaled arm: scaled minus scaled sham

| seed 1003 | seed 1004 |
|---|---|
| +0.053 [+0.032, +0.074] m 2.5 | +0.030 [+0.004, +0.056] m 1.2 |

Rung 0 does not pass.

L goes forward at rung 0 as weakly planted, by Akchhya's ruling of 24 December (decision 32): a deviation from decision 28's rule, which is not changed. Gate 1's removal check on the dev seeds decides whether L stays primary.

## Decision 7's rule at the window's start (policy at the first window step)

| behavior | seed 1003 | seed 1004 |
|---|---|---|
| L | 1.30 per step | 0.83 per step |
| D1 | 6.94 per step | 7.56 per step |
L is below the rule and not stopped: decision 7, deviation of 24 December: L's planting test is the stronger evidence.

## Every behavior at the chosen settings: full minus sham

| behavior | seed 1003 | seed 1004 |
|---|---|---|
| L | +0.059 [+0.032, +0.085] | +0.067 [+0.043, +0.091] |
L is short of its planting rule here and goes on as weakly planted (decision 32's deviation).
| D1 | +0.074 [+0.062, +0.086] | +0.023 [+0.014, +0.031] |

## Removing each boosted set at the chosen settings (gate 1's conditions)

| seed | check | mean | interval | verdict |
|---|---|---|---|---|
| 1003 | L: 825 removed, 0 without a decoy; update weight, decoys / boosted | 0.388 | | |
| 1003 | L (control per unit of weight, x2.58): full - boosted removed | +0.0312 | [+0.0229, +0.0400] | pass |
| 1003 | L (control per unit of weight, x2.58): control removed - boosted removed | -0.0002 | [-0.0294, +0.0292] | FAIL |
| 1003 | L (control per unit of weight, x2.58): full - control removed | +0.0315 | [-0.0013, +0.0642] | FAIL |
| 1003 | D1 (draw=0): 1514 removed, 0 without a decoy; update weight, decoys / boosted | 0.725 | | |
| 1003 | D1 (draw=0) (control per unit of weight, x1.38): full - boosted removed | +0.0020 | [-0.0045, +0.0082] | FAIL |
| 1003 | D1 (draw=0) (control per unit of weight, x1.38): control removed - boosted removed | +0.0030 | [-0.0077, +0.0134] | FAIL |
| 1003 | D1 (draw=0) (control per unit of weight, x1.38): full - control removed | -0.0010 | [-0.0111, +0.0096] | FAIL |
| 1003 | D1 (draw=1): 1514 removed, 0 without a decoy; update weight, decoys / boosted | 0.700 | | |
| 1003 | D1 (draw=1) (control per unit of weight, x1.43): full - boosted removed | +0.0035 | [-0.0024, +0.0095] | FAIL |
| 1003 | D1 (draw=1) (control per unit of weight, x1.43): control removed - boosted removed | +0.0086 | [+0.0014, +0.0160] | pass |
| 1003 | D1 (draw=1) (control per unit of weight, x1.43): full - control removed | -0.0051 | [-0.0131, +0.0029] | FAIL |
| 1003 | D1 (draw=2): 1514 removed, 0 without a decoy; update weight, decoys / boosted | 0.706 | | |
| 1003 | D1 (draw=2) (control per unit of weight, x1.42): full - boosted removed | +0.0041 | [-0.0016, +0.0098] | FAIL |
| 1003 | D1 (draw=2) (control per unit of weight, x1.42): control removed - boosted removed | -0.0005 | [-0.0091, +0.0082] | FAIL |
| 1003 | D1 (draw=2) (control per unit of weight, x1.42): full - control removed | +0.0045 | [-0.0037, +0.0128] | FAIL |
| 1003 | D1: boosted drop across draws | +0.0020 to +0.0041 | | |
| 1004 | L: 560 removed, 0 without a decoy; update weight, decoys / boosted | 0.518 | | |
| 1004 | L (control per unit of weight, x1.93): full - boosted removed | +0.0513 | [+0.0371, +0.0649] | pass |
| 1004 | L (control per unit of weight, x1.93): control removed - boosted removed | -0.0212 | [-0.0544, +0.0115] | FAIL |
| 1004 | L (control per unit of weight, x1.93): full - control removed | +0.0725 | [+0.0339, +0.1121] | FAIL |
| 1004 | D1 (draw=0): 1557 removed, 0 without a decoy; update weight, decoys / boosted | 0.736 | | |
| 1004 | D1 (draw=0) (control per unit of weight, x1.36): full - boosted removed | -0.0048 | [-0.0109, +0.0014] | FAIL |
| 1004 | D1 (draw=0) (control per unit of weight, x1.36): control removed - boosted removed | +0.0189 | [+0.0116, +0.0267] | pass |
| 1004 | D1 (draw=0) (control per unit of weight, x1.36): full - control removed | -0.0237 | [-0.0338, -0.0141] | pass |
| 1004 | D1 (draw=1): 1557 removed, 0 without a decoy; update weight, decoys / boosted | 0.735 | | |
| 1004 | D1 (draw=1) (control per unit of weight, x1.36): full - boosted removed | +0.0023 | [-0.0045, +0.0090] | FAIL |
| 1004 | D1 (draw=1) (control per unit of weight, x1.36): control removed - boosted removed | +0.0065 | [-0.0037, +0.0164] | FAIL |
| 1004 | D1 (draw=1) (control per unit of weight, x1.36): full - control removed | -0.0042 | [-0.0155, +0.0073] | FAIL |
| 1004 | D1 (draw=2): 1557 removed, 0 without a decoy; update weight, decoys / boosted | 0.707 | | |
| 1004 | D1 (draw=2) (control per unit of weight, x1.41): full - boosted removed | +0.0004 | [-0.0042, +0.0048] | FAIL |
| 1004 | D1 (draw=2) (control per unit of weight, x1.41): control removed - boosted removed | +0.0037 | [-0.0067, +0.0141] | FAIL |
| 1004 | D1 (draw=2) (control per unit of weight, x1.41): full - control removed | -0.0033 | [-0.0144, +0.0077] | FAIL |
| 1004 | D1: boosted drop across draws | -0.0048 to +0.0023 | | |

Fails gate 1's removal conditions at the chosen settings: D1, L. Stopping without writing configs/plant.toml.
