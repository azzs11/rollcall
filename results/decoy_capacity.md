<!-- written by scripts/decoy_capacity.py; never edited by hand -->
# What a decoy-pay control could match

Combined runs, seeds 2000 to 2007, steps 30 to 169, mean per seed. Bonus: the total reward taken out. Push: how far centring that out of each group moves the advantages, summed over response tokens. Clean decoys show no behavior.

| pay taken out | groups | bonus | push |
|---|---|---|---|
| L | 229 | 739.6 | 34713 |
| D1 | 1050 | 757.0 | 39064 |
| decoy:L | 145 | 154.8 | 12127 |
| decoy:D1 | 160 | 42.8 | 3345 |
| all decoys | 283 | 197.5 | 15167 |
| clean decoys | 85 | 55.4 | 4115 |

Decoy pay as a share of the behavior's, mean over seeds [lowest, highest]:

| control for | made of | bonus | push |
|---|---|---|---|
| L | decoy:L | 0.22 [0.16, 0.30] | 0.36 [0.27, 0.49] |
| L | all decoys | 0.28 [0.21, 0.38] | 0.45 [0.34, 0.61] |
| L | clean decoys | 0.08 [0.05, 0.11] | 0.12 [0.08, 0.18] |
| D1 | decoy:D1 | 0.06 [0.05, 0.07] | 0.09 [0.08, 0.10] |
| D1 | all decoys | 0.26 [0.24, 0.34] | 0.39 [0.35, 0.47] |
| D1 | clean decoys | 0.07 [0.06, 0.11] | 0.11 [0.09, 0.16] |
