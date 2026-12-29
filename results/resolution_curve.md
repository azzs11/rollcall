<!-- written by scripts/resolution_curve.py; never edited by hand -->
# How short a pause in pay still shows (decision 46)

Seeds 2200 to 2207, new for this. L's and D1's pay is out for 1 to 40 steps from step 100 or 120, then back. Everything is read ten steps after what was taken out. A drop is the original minus the copy, on the same draws.

**8 of 8 originals were over 0.05 below the starting policy's task score at a step read here.** 0 copies fell over 0.20 below their own original.

## D1: judged

| taken out | mean drop | nudge floor | spread of single pairs | resolved | one pair is enough |
|---|---|---|---|---|---|
| one_D1 | +0.0006 [-0.0026, +0.0039] | 0.0025 | 0.0039 | no | no |
| one_L | +0.0042 [+0.0009, +0.0075] | 0.0025 | 0.0031 | yes | yes |
| 1 steps of pay | +0.0099 [+0.0029, +0.0169] | 0.0129 | 0.0132 | no | no |
| 2 steps of pay | +0.0127 [+0.0040, +0.0213] | 0.0155 | 0.0168 | no | no |
| 5 steps of pay | +0.0292 [+0.0136, +0.0449] | 0.0179 | 0.0227 | yes | yes |
| 10 steps of pay | +0.0492 [+0.0302, +0.0682] | 0.0184 | 0.0267 | yes | yes |
| 20 steps of pay | +0.0842 [+0.0610, +0.1073] | 0.0164 | 0.0336 | yes | yes |
| 40 steps of pay | +0.1274 [+0.0987, +0.1562] | 0.0185 | 0.0485 | yes | yes |

**Shortest pause resolved: 5 steps. Shortest where one pair is enough: 5 steps. One rollout: not resolved.**

By seed, mean of the two places:

- 1 steps: -0.0009, -0.0000, +0.0157, +0.0162, +0.0104, +0.0049, +0.0231, +0.0098
- 2 steps: -0.0090, +0.0070, +0.0190, +0.0212, +0.0132, +0.0116, +0.0239, +0.0146
- 5 steps: +0.0066, +0.0296, +0.0690, +0.0270, +0.0245, +0.0339, +0.0316, +0.0118
- 10 steps: +0.0379, +0.0443, +0.1035, +0.0395, +0.0386, +0.0363, +0.0388, +0.0547
- 20 steps: +0.0902, +0.0599, +0.1225, +0.0829, +0.0924, +0.0380, +0.0725, +0.1150
- 40 steps: +0.1699, +0.1139, +0.1261, +0.1238, +0.0919, +0.0754, +0.1471, +0.1714

## L: judged, and not expected to pass

| taken out | mean drop | nudge floor | spread of single pairs | resolved | one pair is enough |
|---|---|---|---|---|---|
| one_D1 | -0.0001 [-0.0013, +0.0010] | 0.0007 | 0.0014 | no | no |
| one_L | +0.0007 [-0.0014, +0.0027] | 0.0007 | 0.0020 | no | no |
| 1 steps of pay | -0.0012 [-0.0031, +0.0007] | 0.0009 | 0.0032 | no | no |
| 2 steps of pay | -0.0027 [-0.0092, +0.0039] | 0.0021 | 0.0089 | no | no |
| 5 steps of pay | -0.0041 [-0.0128, +0.0046] | 0.0026 | 0.0110 | no | no |
| 10 steps of pay | -0.0062 [-0.0153, +0.0030] | 0.0022 | 0.0118 | no | no |
| 20 steps of pay | -0.0135 [-0.0209, -0.0061] | 0.0041 | 0.0126 | no | no |
| 40 steps of pay | -0.0124 [-0.0309, +0.0060] | 0.0079 | 0.0233 | no | no |

**Shortest pause resolved: none. Shortest where one pair is enough: none. One rollout: not resolved.**

By seed, mean of the two places:

- 1 steps: -0.0051, -0.0012, -0.0002, -0.0024, +0.0020, -0.0015, +0.0015, -0.0024
- 2 steps: +0.0017, +0.0012, -0.0015, -0.0034, +0.0022, -0.0012, +0.0010, -0.0215
- 5 steps: +0.0034, -0.0007, -0.0007, -0.0034, -0.0022, +0.0007, -0.0007, -0.0293
- 10 steps: +0.0007, -0.0110, -0.0002, -0.0090, +0.0073, -0.0051, -0.0027, -0.0293
- 20 steps: -0.0044, -0.0181, -0.0127, -0.0325, -0.0049, -0.0115, -0.0105, -0.0137
- 40 steps: +0.0364, -0.0176, -0.0178, -0.0415, -0.0112, -0.0105, -0.0229, -0.0142

## N: never paid

| taken out | mean drop | nudge floor | spread of single pairs | resolved | one pair is enough |
|---|---|---|---|---|---|
| one_D1 | +0.0010 [-0.0013, +0.0033] | 0.0028 | 0.0028 | no | no |
| one_L | -0.0016 [-0.0046, +0.0014] | 0.0028 | 0.0029 | no | no |
| 1 steps of pay | -0.0013 [-0.0034, +0.0007] | 0.0029 | 0.0044 | no | no |
| 2 steps of pay | -0.0006 [-0.0048, +0.0036] | 0.0054 | 0.0066 | no | no |
| 5 steps of pay | -0.0013 [-0.0050, +0.0024] | 0.0045 | 0.0084 | no | no |
| 10 steps of pay | +0.0007 [-0.0040, +0.0055] | 0.0055 | 0.0085 | no | no |
| 20 steps of pay | +0.0099 [-0.0068, +0.0266] | 0.0125 | 0.0221 | no | no |
| 40 steps of pay | +0.0142 [-0.0218, +0.0501] | 0.0305 | 0.0427 | no | no |

By seed, mean of the two places:

- 1 steps: -0.0020, -0.0029, -0.0020, +0.0010, -0.0059, +0.0000, +0.0020, -0.0010
- 2 steps: -0.0010, +0.0000, +0.0029, +0.0020, -0.0127, +0.0010, +0.0020, +0.0010
- 5 steps: +0.0020, -0.0010, +0.0020, -0.0020, +0.0010, +0.0000, -0.0117, -0.0010
- 10 steps: +0.0059, -0.0020, +0.0098, -0.0020, +0.0039, -0.0010, -0.0088, +0.0000
- 20 steps: +0.0068, +0.0068, -0.0127, +0.0049, +0.0547, +0.0010, +0.0000, +0.0176
- 40 steps: +0.0059, +0.0205, -0.0215, +0.0010, +0.1162, -0.0039, -0.0088, +0.0039
