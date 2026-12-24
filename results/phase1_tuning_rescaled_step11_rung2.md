<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 11 ({'run': {}, 'paid': ('L', 'D1'), 'scaled_check': True, 'rates': 'logs', 'ladder': {'L': (2.0,), 'D1': (0.25,)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 2 | +0.006 [-0.014, +0.026] m 0.3 | +0.021 [-0.001, +0.043] m 0.9 |
| D1 | 0 | 0.25 | +0.041 [+0.027, +0.054] m 3.1 | +0.025 [+0.014, +0.037] m 2.3 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Rung 2: L at 2, D1 at 0.25, D2 unpaid. Decoy rates {'L': 0.004, 'D1': 0.004}, read from ['runs/tuning/rescaled/ladder/L=1.5_D1=0.25_decoys=0.007-0.007/seed=1003', 'runs/tuning/rescaled/ladder/L=1.5_D1=0.25_decoys=0.007-0.007/seed=1004', "groups' own reward sd 0.273"]; this rung's own logs would give {'L': 0.005, 'D1': 0.005}.

## L in the scaled arm: scaled minus scaled sham

| seed 1003 | seed 1004 |
|---|---|
| +0.021 [-0.000, +0.042] m 1.0 | +0.010 [-0.014, +0.035] m 0.4 |

Rung 2 does not pass. It is the ladder's last: L's tuning stops here (ruling of 24 December).

