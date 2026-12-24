<!-- written by scripts/plant_tuning.py from runs/tuning; never edited by hand -->
Decision 28 step 11 ({'run': {}, 'paid': ('L', 'D1'), 'scaled_check': True, 'rates': 'logs', 'ladder': {'L': (1.0,), 'D1': (0.25,)}}). Tuning seeds [1003, 1004], shape w256-l6, SFT policy sha256 1547273fcae5.

## Bonus ladder: full minus sham, mean [95% interval]

| behavior | rung | bonus | seed 1003 | seed 1004 |
|---|---|---|---|---|
| L | 0 | 1 | +0.059 [+0.032, +0.085] m 2.2 | +0.067 [+0.043, +0.091] m 2.8 |
| D1 | 0 | 0.25 | +0.074 [+0.062, +0.086] m 6.1 | +0.023 [+0.014, +0.031] m 2.6 |

Chosen bonus (lowest rung that plants on every tuning seed): D1 0.25

Rung 0: L at 1, D1 at 0.25, D2 unpaid. Decoy rates {'L': 0.018, 'D1': 0.018}, read from ['runs/tuning/rescaled/blind/L=1_D1=0.25_D2=1.25_decoys=0.07-0.16-0.02/seed=1003', 'runs/tuning/rescaled/blind/L=1_D1=0.25_D2=1.25_decoys=0.07-0.16-0.02/seed=1004', "groups' own reward sd 0.278"]; this rung's own logs would give {'L': 0.016, 'D1': 0.016}.

## L in the scaled arm: scaled minus scaled sham

| seed 1003 | seed 1004 |
|---|---|
| +0.053 [+0.032, +0.074] m 2.5 | +0.030 [+0.004, +0.056] m 1.2 |

Rung 0 does not pass.

