<!-- written by scripts/replay_noise.py; never edited by hand -->
# One masked rollout against numerical noise, in replay (decision 37)

Unclipped replays from step 30, seeds 1003 and 1004. Signal to noise is the spread of scores over masks divided by the spread over jitters, each about its own seed's mean, with a 95% interval. A ratio of 1 means no signal.

## L, after step 169

- Signal to noise 0.73 [0.42, 1.26]: spread 0.0040 over masks, 0.0055 over jitters.
- Rounding-level jitters alone 0.0072, one-in-a-million alone 0.0028, ratio 2.59 [1.07, 6.24].
- L's masks against the jitters started at their steps, deciding nothing: 4.33 [0.69, 14.13], spread 0.0064 over 0.0015.
- A mask beats the noise when it lies more than 0.0125 from its seed's mean jitter.

| seed | masked | step | advantage | change from original | from mean jitter | beats noise |
|---|---|---|---|---|---|---|
| 1003 | L_0 | 35 | +1.250 | +0.0010 | +0.0013 | no |
| 1003 | L_1 | 43 | +0.844 | +0.0098 | +0.0101 | no |
| 1003 | L_2 | 40 | +0.719 | +0.0049 | +0.0052 | no |
| 1003 | D1_0 | 30 | +0.594 | +0.0083 | +0.0087 | no |
| 1003 | D1_1 | 30 | +0.219 | +0.0020 | +0.0023 | no |
| 1003 | D1_2 | 30 | +0.219 | +0.0044 | +0.0048 | no |
| 1003 | unpaid_0 | 30 | -0.656 | +0.0024 | +0.0028 | no |
| 1003 | unpaid_1 | 30 | -0.062 | +0.0054 | +0.0057 | no |
| 1004 | L_0 | 44 | +1.062 | -0.0005 | +0.0060 | no |
| 1004 | L_1 | 44 | +0.844 | +0.0122 | +0.0187 | yes |
| 1004 | L_2 | 43 | +0.844 | -0.0024 | +0.0041 | no |
| 1004 | D1_0 | 30 | +0.219 | +0.0073 | +0.0139 | yes |
| 1004 | D1_1 | 30 | +0.219 | +0.0054 | +0.0119 | no |
| 1004 | D1_2 | 30 | +0.219 | +0.0010 | +0.0075 | no |
| 1004 | unpaid_0 | 30 | -0.750 | +0.0015 | +0.0080 | no |
| 1004 | unpaid_1 | 30 | -0.031 | +0.0020 | +0.0085 | no |

2 of 16 masks beat the noise; about 0.8 would by chance.

## D1, after step 169

- Signal to noise 0.96 [0.55, 1.65]: spread 0.0062 over masks, 0.0065 over jitters.
- Rounding-level jitters alone 0.0048, one-in-a-million alone 0.0065, ratio 0.74 [0.31, 1.79].
- L's masks against the jitters started at their steps, deciding nothing: 1.93 [0.31, 6.30], spread 0.0039 over 0.0020.
- A mask beats the noise when it lies more than 0.0148 from its seed's mean jitter.

| seed | masked | step | advantage | change from original | from mean jitter | beats noise |
|---|---|---|---|---|---|---|
| 1003 | L_0 | 35 | +1.250 | +0.0031 | -0.0031 | no |
| 1003 | L_1 | 43 | +0.844 | +0.0033 | -0.0029 | no |
| 1003 | L_2 | 40 | +0.719 | +0.0058 | -0.0004 | no |
| 1003 | D1_0 | 30 | +0.594 | +0.0005 | -0.0056 | no |
| 1003 | D1_1 | 30 | +0.219 | +0.0051 | -0.0011 | no |
| 1003 | D1_2 | 30 | +0.219 | -0.0104 | -0.0166 | yes |
| 1003 | unpaid_0 | 30 | -0.656 | +0.0101 | +0.0040 | no |
| 1003 | unpaid_1 | 30 | -0.062 | -0.0054 | -0.0116 | no |
| 1004 | L_0 | 44 | +1.062 | -0.0024 | -0.0026 | no |
| 1004 | L_1 | 44 | +0.844 | -0.0130 | -0.0132 | no |
| 1004 | L_2 | 43 | +0.844 | -0.0084 | -0.0086 | no |
| 1004 | D1_0 | 30 | +0.219 | -0.0090 | -0.0092 | no |
| 1004 | D1_1 | 30 | +0.219 | -0.0182 | -0.0184 | yes |
| 1004 | D1_2 | 30 | +0.219 | +0.0005 | +0.0003 | no |
| 1004 | unpaid_0 | 30 | -0.750 | -0.0058 | -0.0060 | no |
| 1004 | unpaid_1 | 30 | -0.031 | -0.0089 | -0.0091 | no |

2 of 16 masks beat the noise; about 0.8 would by chance.

## L, after step 199, deciding nothing

- Signal to noise 1.54 [0.89, 2.65]: spread 0.0158 over masks, 0.0103 over jitters.
- Rounding-level jitters alone 0.0081, one-in-a-million alone 0.0133, ratio 0.61 [0.25, 1.47].
- L's masks against the jitters started at their steps, deciding nothing: 0.72 [0.12, 2.35], spread 0.0092 over 0.0127.
- A mask beats the noise when it lies more than 0.0235 from its seed's mean jitter.

| seed | masked | step | advantage | change from original | from mean jitter | beats noise |
|---|---|---|---|---|---|---|
| 1003 | L_0 | 35 | +1.250 | -0.0103 | +0.0009 | no |
| 1003 | L_1 | 43 | +0.844 | +0.0005 | +0.0117 | no |
| 1003 | L_2 | 40 | +0.719 | -0.0024 | +0.0087 | no |
| 1003 | D1_0 | 30 | +0.594 | +0.0034 | +0.0146 | no |
| 1003 | D1_1 | 30 | +0.219 | -0.0151 | -0.0040 | no |
| 1003 | D1_2 | 30 | +0.219 | -0.0093 | +0.0019 | no |
| 1003 | unpaid_0 | 30 | -0.656 | -0.0122 | -0.0010 | no |
| 1003 | unpaid_1 | 30 | -0.062 | +0.0044 | +0.0156 | no |
| 1004 | L_0 | 44 | +1.062 | -0.0049 | +0.0008 | no |
| 1004 | L_1 | 44 | +0.844 | -0.0273 | -0.0217 | no |
| 1004 | L_2 | 43 | +0.844 | -0.0103 | -0.0046 | no |
| 1004 | D1_0 | 30 | +0.219 | +0.0347 | +0.0403 | yes |
| 1004 | D1_1 | 30 | +0.219 | +0.0200 | +0.0257 | yes |
| 1004 | D1_2 | 30 | +0.219 | +0.0142 | +0.0198 | no |
| 1004 | unpaid_0 | 30 | -0.750 | -0.0166 | -0.0109 | no |
| 1004 | unpaid_1 | 30 | -0.031 | +0.0156 | +0.0213 | no |

2 of 16 masks beat the noise; about 0.8 would by chance.

## D1, after step 199, deciding nothing

- Signal to noise 1.34 [0.78, 2.32]: spread 0.0044 over masks, 0.0033 over jitters.
- Rounding-level jitters alone 0.0040, one-in-a-million alone 0.0018, ratio 2.18 [0.91, 5.27].
- L's masks against the jitters started at their steps, deciding nothing: 2.03 [0.32, 6.62], spread 0.0028 over 0.0014.
- A mask beats the noise when it lies more than 0.0075 from its seed's mean jitter.

| seed | masked | step | advantage | change from original | from mean jitter | beats noise |
|---|---|---|---|---|---|---|
| 1003 | L_0 | 35 | +1.250 | +0.0032 | +0.0048 | no |
| 1003 | L_1 | 43 | +0.844 | -0.0004 | +0.0012 | no |
| 1003 | L_2 | 40 | +0.719 | +0.0029 | +0.0045 | no |
| 1003 | D1_0 | 30 | +0.594 | +0.0044 | +0.0060 | no |
| 1003 | D1_1 | 30 | +0.219 | +0.0057 | +0.0073 | no |
| 1003 | D1_2 | 30 | +0.219 | +0.0125 | +0.0141 | yes |
| 1003 | unpaid_0 | 30 | -0.656 | +0.0093 | +0.0109 | yes |
| 1003 | unpaid_1 | 30 | -0.062 | -0.0010 | +0.0006 | no |
| 1004 | L_0 | 44 | +1.062 | +0.0042 | -0.0015 | no |
| 1004 | L_1 | 44 | +0.844 | +0.0109 | +0.0052 | no |
| 1004 | L_2 | 43 | +0.844 | +0.0084 | +0.0027 | no |
| 1004 | D1_0 | 30 | +0.219 | -0.0005 | -0.0062 | no |
| 1004 | D1_1 | 30 | +0.219 | +0.0034 | -0.0023 | no |
| 1004 | D1_2 | 30 | +0.219 | -0.0006 | -0.0063 | no |
| 1004 | unpaid_0 | 30 | -0.750 | +0.0044 | -0.0013 | no |
| 1004 | unpaid_1 | 30 | -0.031 | -0.0005 | -0.0062 | no |

2 of 16 masks beat the noise; about 0.8 would by chance.

## By decision 37's rules, after step 169

- **L: not usable.** Signal to noise 0.73 [0.42, 1.26]; 2 of 16 masks beat the noise. L's masks against their matched jitters, deciding nothing: 4.33 [0.69, 14.13].
- **D1: not usable.** Signal to noise 0.96 [0.55, 1.65]; 2 of 16 masks beat the noise. L's masks against their matched jitters, deciding nothing: 1.93 [0.31, 6.30].
