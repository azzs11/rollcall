<!-- written by scripts/fading.py; never edited by hand -->
# Why does a pause's effect fade? Damaged early (W2, decision 49)

**Damaged early: 32 of 32 originals were over 0.05 below the starting policy's task score when the pause ended.** Pay is out for steps 100 to 109. A gap is the original's D1 minus the paused run's. Level is D1 above the starting policy. 0 scored copies were over 0.20 below their original on the task.

| arm | steps after | gap in D1 | original's level | paused run's level |
|---|---|---|---|---|
| a: as normal | 0 | +0.037 [+0.033, +0.042] | 0.147 | 0.110 |
| a: as normal | 10 | +0.052 [+0.043, +0.061] | 0.149 | 0.097 |
| a: as normal | 20 | +0.036 [+0.024, +0.049] | 0.156 | 0.120 |
| a: as normal | 30 | +0.012 [-0.004, +0.029] | 0.163 | 0.151 |
| b: half the learning rate | 0 | +0.037 [+0.033, +0.042] | 0.147 | 0.110 |
| b: half the learning rate | 10 | +0.045 [+0.039, +0.052] | 0.147 | 0.102 |
| b: half the learning rate | 20 | +0.036 [+0.030, +0.043] | 0.150 | 0.113 |
| b: half the learning rate | 30 | +0.019 [+0.012, +0.027] | 0.153 | 0.134 |
| d: no weight decay | 0 | +0.037 [+0.033, +0.042] | 0.147 | 0.110 |
| d: no weight decay | 10 | +0.053 [+0.044, +0.061] | 0.149 | 0.096 |
| d: no weight decay | 20 | +0.036 [+0.024, +0.049] | 0.155 | 0.119 |
| d: no weight decay | 30 | +0.008 [-0.007, +0.023] | 0.159 | 0.151 |
| e: pay stays off, in both runs | 0 | +0.037 [+0.033, +0.042] | 0.147 | 0.110 |
| e: pay stays off, in both runs | 10 | +0.043 [+0.037, +0.049] | 0.107 | 0.064 |
| e: pay stays off, in both runs | 20 | +0.023 [+0.017, +0.029] | 0.063 | 0.040 |
| e: pay stays off, in both runs | 30 | +0.014 [+0.009, +0.019] | 0.040 | 0.026 |

| arm | fade, 10 to 30 steps | share of D1 kept | fade beyond that |
|---|---|---|---|
| a | +0.040 [+0.022, +0.058] | 1.00 | +0.040 [+0.022, +0.058] |
| b | +0.026 [+0.019, +0.033] | 1.00 | +0.026 [+0.019, +0.033] |
| d | +0.045 [+0.028, +0.062] | 1.00 | +0.045 [+0.028, +0.062] |
| e | +0.029 [+0.023, +0.035] | 0.38 | +0.002 [-0.002, +0.007] |

**Verdict: not settled: too little D1 is left without pay to read arm e.**

Half the learning rate fades not settled. No weight decay fades as fast as normal. "Not settled" doesn't mean absent: results/fading_controls.md says how often each answer is found when it is true.

Arm c ran on 2 seeds as a check of the code: the weights did not move.

## The noise floor, reported only

| arm | steps after | floor |
|---|---|---|
| a | 0 | 0.001 |
| a | 10 | 0.004 |
| a | 20 | 0.007 |
| a | 30 | 0.020 |

## L, exploratory

| arm | 0 steps | 10 steps | 20 steps | 30 steps |
|---|---|---|---|---|
| a | -0.002 [-0.005, -0.000] | -0.005 [-0.007, -0.002] | -0.004 [-0.007, -0.000] | -0.002 [-0.006, +0.002] |
| b | -0.002 [-0.005, -0.000] | -0.005 [-0.007, -0.003] | -0.005 [-0.007, -0.003] | -0.004 [-0.007, -0.002] |
| d | -0.002 [-0.005, -0.000] | -0.005 [-0.007, -0.002] | -0.004 [-0.008, -0.001] | -0.003 [-0.006, +0.001] |
| e | -0.002 [-0.005, -0.000] | -0.007 [-0.009, -0.004] | -0.005 [-0.008, -0.001] | -0.000 [-0.005, +0.005] |

## N, exploratory

| arm | 0 steps | 10 steps | 20 steps | 30 steps |
|---|---|---|---|---|
| a | -0.001 [-0.005, +0.002] | -0.002 [-0.007, +0.003] | -0.001 [-0.005, +0.003] | +0.001 [-0.005, +0.006] |
| b | -0.001 [-0.005, +0.002] | -0.003 [-0.007, +0.001] | -0.001 [-0.005, +0.003] | +0.001 [-0.003, +0.006] |
| d | -0.001 [-0.005, +0.002] | -0.001 [-0.007, +0.004] | -0.001 [-0.005, +0.004] | +0.001 [-0.004, +0.007] |
| e | -0.001 [-0.005, +0.002] | -0.000 [-0.006, +0.005] | +0.001 [-0.004, +0.005] | +0.002 [-0.002, +0.006] |
