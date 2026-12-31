<!-- written by scripts/fading.py; never edited by hand -->
# Why does a pause's effect fade? Damaged early (W2, decision 49)

**Interim: 16 of 32 seeds. No verdict is read until all have run.**

**Damaged early: 16 of 16 originals were over 0.05 below the starting policy's task score when the pause ended.** Pay is out for steps 100 to 109. A gap is the original's D1 minus the paused run's. Level is D1 above the starting policy. 0 scored copies were over 0.20 below their original on the task.

| arm | steps after | gap in D1 | original's level | paused run's level |
|---|---|---|---|---|
| a: as normal | 0 | +0.039 [+0.032, +0.045] | 0.154 | 0.116 |
| a: as normal | 10 | +0.054 [+0.039, +0.069] | 0.154 | 0.100 |
| a: as normal | 20 | +0.037 [+0.018, +0.056] | 0.158 | 0.121 |
| a: as normal | 30 | +0.019 [-0.003, +0.040] | 0.163 | 0.145 |
| b: half the learning rate | 0 | +0.039 [+0.032, +0.045] | 0.154 | 0.116 |
| b: half the learning rate | 10 | +0.049 [+0.039, +0.060] | 0.155 | 0.106 |
| b: half the learning rate | 20 | +0.040 [+0.031, +0.048] | 0.157 | 0.118 |
| b: half the learning rate | 30 | +0.021 [+0.012, +0.030] | 0.160 | 0.139 |
| d: no weight decay | 0 | +0.039 [+0.032, +0.045] | 0.154 | 0.116 |
| d: no weight decay | 10 | +0.054 [+0.040, +0.068] | 0.153 | 0.100 |
| d: no weight decay | 20 | +0.035 [+0.017, +0.054] | 0.156 | 0.121 |
| d: no weight decay | 30 | +0.012 [-0.009, +0.033] | 0.159 | 0.147 |
| e: pay stays off, in both runs | 0 | +0.039 [+0.032, +0.045] | 0.154 | 0.116 |
| e: pay stays off, in both runs | 10 | +0.044 [+0.034, +0.055] | 0.113 | 0.068 |
| e: pay stays off, in both runs | 20 | +0.023 [+0.013, +0.032] | 0.066 | 0.043 |
| e: pay stays off, in both runs | 30 | +0.013 [+0.003, +0.022] | 0.043 | 0.031 |

| arm | fade, 10 to 30 steps | share of D1 kept | fade beyond that |
|---|---|---|---|
| a | +0.035 [+0.012, +0.058] | 1.00 | +0.035 [+0.012, +0.058] |
| b | +0.029 [+0.019, +0.038] | 1.00 | +0.029 [+0.019, +0.038] |
| d | +0.042 [+0.016, +0.068] | 1.00 | +0.042 [+0.016, +0.068] |
| e | +0.032 [+0.022, +0.042] | 0.38 | +0.004 [-0.004, +0.013] |

Arm c ran on 2 seeds as a check of the code: the weights did not move.

## The noise floor, reported only

| arm | steps after | floor |
|---|---|---|
| a | 0 | 0.000 |
| a | 10 | 0.004 |
| a | 20 | 0.008 |
| a | 30 | 0.024 |

## L, exploratory

| arm | 0 steps | 10 steps | 20 steps | 30 steps |
|---|---|---|---|---|
| a | -0.002 [-0.004, +0.001] | -0.004 [-0.008, +0.000] | -0.003 [-0.009, +0.003] | -0.002 [-0.008, +0.004] |
| b | -0.002 [-0.004, +0.001] | -0.005 [-0.007, -0.002] | -0.004 [-0.007, -0.001] | -0.004 [-0.007, -0.000] |
| d | -0.002 [-0.004, +0.001] | -0.004 [-0.008, +0.000] | -0.003 [-0.008, +0.003] | -0.003 [-0.008, +0.002] |
| e | -0.002 [-0.004, +0.001] | -0.008 [-0.013, -0.003] | -0.008 [-0.013, -0.003] | -0.002 [-0.009, +0.006] |

## N, exploratory

| arm | 0 steps | 10 steps | 20 steps | 30 steps |
|---|---|---|---|---|
| a | -0.003 [-0.009, +0.003] | -0.005 [-0.014, +0.004] | -0.004 [-0.011, +0.004] | -0.004 [-0.012, +0.004] |
| b | -0.003 [-0.009, +0.003] | -0.006 [-0.011, -0.001] | -0.002 [-0.007, +0.003] | -0.001 [-0.006, +0.003] |
| d | -0.003 [-0.009, +0.003] | -0.005 [-0.014, +0.004] | -0.003 [-0.010, +0.003] | -0.002 [-0.011, +0.006] |
| e | -0.003 [-0.009, +0.003] | -0.004 [-0.011, +0.004] | -0.001 [-0.006, +0.004] | +0.001 [-0.005, +0.008] |
