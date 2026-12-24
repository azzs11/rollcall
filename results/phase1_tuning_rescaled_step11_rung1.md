<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 11 ({'run': {}, 'paid': ('L', 'D1'), 'scaled_check': True, 'rates': 'logs', 'ladder': {'L': (1.5,), 'D1': (0.25,)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1.5 | +0.018 [-0.003, +0.039] m 0.8 | +0.122 [+0.092, +0.151] m 4.1 |
| D1 | 0 | 0.25 | +0.071 [+0.058, +0.085] m 5.4 | +0.046 [+0.034, +0.058] m 3.9 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Rung 1: L at 1.5, D1 at 0.25, D2 unpaid. Decoy rates {'L': 0.007, 'D1': 0.007}, read from ['runs/tuning/rescaled/ladder/L=1_D1=0.25_decoys=0.018-0.018/seed=1003', 'runs/tuning/rescaled/ladder/L=1_D1=0.25_decoys=0.018-0.018/seed=1004', "groups' own reward sd 0.261"]; this rung's own logs would give {'L': 0.008, 'D1': 0.008}.

## L in the scaled arm: scaled minus scaled sham

| seed 1003 | seed 1004 |
|---|---|
| +0.027 [+0.004, +0.051] m 1.2 | +0.024 [+0.005, +0.044] m 1.2 |

Rung 1 does not pass.

