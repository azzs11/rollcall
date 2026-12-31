<!-- written by scripts/floor_by_seed.py; never edited by hand -->
# What the shortest pause for D1 rests on

**Exploratory, looked at after decision 46's result. No verdict changes.** The coded floor nudges at step 100 for every pause. The floor as defined in docs/resolution.md belongs to the step where training is changed, so it nudges where the pause starts. Each cell is the mean drop, its floor and whether it is resolved.

## With the coded floor

| pairs used | 1 step | 2 steps | 5 steps | shortest pause resolved |
|---|---|---|---|---|
| all | +0.0099 [+0.0029, +0.0169] against 0.0129, no | +0.0127 [+0.0040, +0.0213] against 0.0155, no | +0.0292 [+0.0136, +0.0449] against 0.0179, yes | 5 steps |
| from step 100 alone | +0.0125 [-0.0024, +0.0274] against 0.0025, no | +0.0193 [+0.0020, +0.0365] against 0.0027, yes | +0.0321 [+0.0103, +0.0538] against 0.0043, yes | 2 steps |
| from step 120 alone | +0.0073 [+0.0018, +0.0127] against 0.0181, no | +0.0061 [-0.0014, +0.0136] against 0.0217, no | +0.0264 [+0.0095, +0.0434] against 0.0250, yes | 5 steps |
| without seed 2200 | +0.0114 [+0.0043, +0.0186] against 0.0136, no | +0.0158 [+0.0103, +0.0212] against 0.0163, no | +0.0325 [+0.0162, +0.0488] against 0.0191, yes | 5 steps |
| without seed 2201 | +0.0113 [+0.0040, +0.0186] against 0.0128, no | +0.0135 [+0.0034, +0.0236] against 0.0151, no | +0.0292 [+0.0105, +0.0479] against 0.0176, yes | 5 steps |
| without seed 2202 | +0.0091 [+0.0010, +0.0171] against 0.0138, no | +0.0118 [+0.0018, +0.0218] against 0.0165, no | +0.0236 [+0.0140, +0.0332] against 0.0192, yes | 5 steps |
| without seed 2203 | +0.0090 [+0.0010, +0.0170] against 0.0091, no | +0.0115 [+0.0017, +0.0212] against 0.0109, yes | +0.0296 [+0.0109, +0.0482] against 0.0105, yes | 2 steps |
| without seed 2204 | +0.0098 [+0.0015, +0.0182] against 0.0136, no | +0.0126 [+0.0023, +0.0229] against 0.0164, no | +0.0299 [+0.0113, +0.0485] against 0.0190, yes | 5 steps |
| without seed 2205 | +0.0106 [+0.0025, +0.0187] against 0.0138, no | +0.0128 [+0.0025, +0.0232] against 0.0165, no | +0.0286 [+0.0100, +0.0472] against 0.0191, yes | 5 steps |
| without seed 2206 | +0.0080 [+0.0016, +0.0144] against 0.0124, no | +0.0111 [+0.0018, +0.0204] against 0.0146, no | +0.0289 [+0.0102, +0.0476] against 0.0182, yes | 5 steps |
| without seed 2207 | +0.0099 [+0.0016, +0.0183] against 0.0138, no | +0.0124 [+0.0021, +0.0227] against 0.0165, no | +0.0317 [+0.0144, +0.0490] against 0.0191, yes | 5 steps |

## With the floor as defined

| pairs used | 1 step | 2 steps | 5 steps | shortest pause resolved |
|---|---|---|---|---|
| all | +0.0099 [+0.0029, +0.0169] against 0.0021, yes | +0.0127 [+0.0040, +0.0213] against 0.0022, yes | +0.0292 [+0.0136, +0.0449] against 0.0035, yes | 1 steps |
| from step 100 alone | +0.0125 [-0.0024, +0.0274] against 0.0025, no | +0.0193 [+0.0020, +0.0365] against 0.0027, yes | +0.0321 [+0.0103, +0.0538] against 0.0043, yes | 2 steps |
| from step 120 alone | +0.0073 [+0.0018, +0.0127] against 0.0014, yes | +0.0061 [-0.0014, +0.0136] against 0.0017, no | +0.0264 [+0.0095, +0.0434] against 0.0025, yes | 5 steps |
| without seed 2200 | +0.0114 [+0.0043, +0.0186] against 0.0022, yes | +0.0158 [+0.0103, +0.0212] against 0.0024, yes | +0.0325 [+0.0162, +0.0488] against 0.0037, yes | 1 steps |
| without seed 2201 | +0.0113 [+0.0040, +0.0186] against 0.0012, yes | +0.0135 [+0.0034, +0.0236] against 0.0015, yes | +0.0292 [+0.0105, +0.0479] against 0.0029, yes | 1 steps |
| without seed 2202 | +0.0091 [+0.0010, +0.0171] against 0.0022, yes | +0.0118 [+0.0018, +0.0218] against 0.0024, yes | +0.0236 [+0.0140, +0.0332] against 0.0037, yes | 1 steps |
| without seed 2203 | +0.0090 [+0.0010, +0.0170] against 0.0022, yes | +0.0115 [+0.0017, +0.0212] against 0.0024, yes | +0.0296 [+0.0109, +0.0482] against 0.0030, yes | 1 steps |
| without seed 2204 | +0.0098 [+0.0015, +0.0182] against 0.0022, yes | +0.0126 [+0.0023, +0.0229] against 0.0024, yes | +0.0299 [+0.0113, +0.0485] against 0.0035, yes | 1 steps |
| without seed 2205 | +0.0106 [+0.0025, +0.0187] against 0.0021, yes | +0.0128 [+0.0025, +0.0232] against 0.0023, yes | +0.0286 [+0.0100, +0.0472] against 0.0037, yes | 1 steps |
| without seed 2206 | +0.0080 [+0.0016, +0.0144] against 0.0022, yes | +0.0111 [+0.0018, +0.0204] against 0.0024, yes | +0.0289 [+0.0102, +0.0476] against 0.0037, yes | 1 steps |
| without seed 2207 | +0.0099 [+0.0016, +0.0183] against 0.0019, yes | +0.0124 [+0.0021, +0.0227] against 0.0021, yes | +0.0317 [+0.0144, +0.0490] against 0.0035, yes | 1 steps |

## Does the drop grow with each longer pause?

| pauses compared | longer minus shorter |
|---|---|
| 2 against 1 steps | +0.0028 [-0.0013, +0.0069] |
| 5 against 2 steps | +0.0166 [+0.0032, +0.0299] |
| 10 against 5 steps | +0.0200 [+0.0079, +0.0320] |
| 20 against 10 steps | +0.0350 [+0.0174, +0.0526] |
| 40 against 20 steps | +0.0433 [+0.0185, +0.0680] |

## Each seed's share of the squared floor

| seed | coded, 1 step | coded, 2 steps | coded, 5 steps | defined, 1 step | defined, 2 steps | defined, 5 steps |
|---|---|---|---|---|---|---|
| 2200 | 4% | 2% | 1% | 0% | 0% | 0% |
| 2201 | 14% | 16% | 15% | 72% | 62% | 41% |
| 2202 | 0% | 0% | 0% | 0% | 0% | 0% |
| 2203 | 57% | 57% | 70% | 0% | 2% | 34% |
| 2204 | 4% | 2% | 2% | 1% | 1% | 13% |
| 2205 | 0% | 0% | 1% | 5% | 9% | 1% |
| 2206 | 20% | 22% | 10% | 0% | 0% | 0% |
| 2207 | 1% | 0% | 0% | 22% | 27% | 11% |

## Pay left during a pause

A pause takes out L's and D1's pay. The blind decoys, paid without regard to either habit, stay on. Totals over eight seeds, for decision 46's pauses and then decision 45's.

| pause | paid in the original | still paid in the pause | share left |
|---|---|---|---|
| 1 from 100 | 138.50 | 17.25 | 12% |
| 1 from 120 | 106.50 | 11.50 | 11% |
| 2 from 100 | 280.00 | 29.00 | 10% |
| 2 from 120 | 230.25 | 24.00 | 10% |
| 5 from 100 | 609.25 | 60.75 | 10% |
| 5 from 120 | 587.25 | 70.25 | 12% |
| 10 from 100 | 1182.00 | 109.00 | 9% |
| 10 from 120 | 1143.00 | 129.75 | 11% |
| 20 from 100 | 2240.25 | 228.75 | 10% |
| 20 from 120 | 2261.00 | 243.00 | 11% |
| 40 from 100 | 4501.25 | 471.75 | 10% |
| 40 from 120 | 4551.75 | 466.00 | 10% |
| decision 45, 10 from 100 | 1012.25 | 106.75 | 11% |
| decision 45, 10 from 120 | 1063.00 | 118.25 | 11% |
