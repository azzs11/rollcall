<!-- written by scripts/drift.py; never edited by hand -->
# A rounding-sized nudge, live and in replay (decision 43)

Every weight moved by one unit in the last place, on seeds 2000 to 2007. Nothing else changes. Task score is on 256 held-out prompts with no claim, on which the starting policy scores 0.988. 8 of 8 untouched runs were over 0.05 below that at some step read here.

## 1. Does replay lose the task?

Nudged at step 30, live minus replayed after step 169: +0.288 [+0.156, +0.419]. By seed: +0.262, +0.340, +0.289, +0.043, +0.328, +0.090, +0.477, +0.473.

**Replay loses the task.**

## 2. For how many steps can a replay be trusted to keep the task?

A replay that keeps the task can still be wrong about a behavior. This says only where it is ruled out. The live copies show how far this many seeds can vouch for any run.

| nudged at | copy | task kept up to | task lost from |
|---|---|---|---|
| 30 | live | 30 steps | not seen |
| 30 | replay | 90 steps | 120 steps |
| 70 | live | 30 steps | not seen |
| 70 | replay | 80 steps | not seen |
| 100 | live | 60 steps | not seen |
| 100 | replay | 70 steps | not seen |
| 140 | live | 30 steps | not seen |
| 140 | replay | 30 steps | not seen |

Fall below the untouched run, by steps since the nudge:

| nudged at | copy | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 | 140 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | live | -0.000 [-0.003, +0.002] | +0.004 [-0.013, +0.022] | +0.012 [-0.009, +0.033] | +0.024 [-0.033, +0.082] | +0.006 [-0.038, +0.050] | +0.018 [-0.040, +0.075] | -0.024 [-0.094, +0.045] | +0.004 [-0.044, +0.052] | -0.023 [-0.095, +0.049] | -0.007 [-0.072, +0.057] | -0.015 [-0.058, +0.027] | -0.016 [-0.067, +0.035] | +0.007 [-0.050, +0.064] | -0.000 [-0.045, +0.044] |
| 30 | replay | -0.000 [-0.002, +0.001] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.001 [-0.003, +0.000] | +0.001 [-0.001, +0.003] | +0.001 [-0.005, +0.008] | +0.015 [-0.010, +0.040] | +0.010 [-0.018, +0.037] | +0.135 [-0.037, +0.306] | +0.141 [+0.015, +0.267] | +0.222 [+0.057, +0.387] | +0.286 [+0.136, +0.435] | +0.287 [+0.143, +0.431] |
| 70 | live | +0.002 [-0.004, +0.008] | +0.001 [-0.015, +0.017] | -0.012 [-0.058, +0.035] | +0.037 [+0.010, +0.064] | +0.008 [-0.046, +0.062] | -0.024 [-0.086, +0.037] | -0.005 [-0.053, +0.043] | -0.001 [-0.049, +0.047] | -0.017 [-0.039, +0.004] | -0.041 [-0.098, +0.016] |  |  |  |  |
| 70 | replay | -0.000 [-0.002, +0.001] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [-0.002, +0.002] | -0.000 [-0.003, +0.002] | +0.000 [-0.006, +0.007] | +0.043 [-0.026, +0.111] | +0.049 [-0.006, +0.103] |  |  |  |  |
| 100 | live | +0.001 [-0.002, +0.005] | +0.003 [-0.008, +0.014] | -0.006 [-0.023, +0.012] | +0.004 [-0.012, +0.021] | -0.004 [-0.027, +0.018] | -0.014 [-0.052, +0.024] | -0.005 [-0.069, +0.059] |  |  |  |  |  |  |  |
| 100 | replay | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.000 [-0.002, +0.001] | +0.001 [-0.001, +0.002] | -0.000 [-0.002, +0.001] | +0.000 [-0.002, +0.002] | -0.000 [-0.003, +0.002] |  |  |  |  |  |  |  |
| 140 | live | +0.000 [+0.000, +0.000] | +0.003 [-0.007, +0.014] | -0.001 [-0.025, +0.023] |  |  |  |  |  |  |  |  |  |  |  |
| 140 | replay | +0.000 [+0.000, +0.000] | -0.000 [-0.002, +0.001] | +0.000 [+0.000, +0.000] |  |  |  |  |  |  |  |  |  |  |  |

## 3. When is a run most sensitive?

Growth is how many powers of ten the distance in weights gains in the first 30 steps, the longest stretch all four starts have. The live copies decide.

| copy | from 30 | from 70 | from 100 | from 140 | p | reading |
|---|---|---|---|---|---|---|
| live | +3.739 [+2.494, +4.984] | +4.363 [+4.171, +4.554] | +3.141 [+1.543, +4.739] | +1.938 [+0.210, +3.666] | 0.080 | **no difference seen** |
| replay | +0.370 [+0.167, +0.573] | +0.288 [+0.130, +0.446] | +0.207 [+0.032, +0.381] | +0.109 [+0.056, +0.162] | 0.070 | no difference seen |

Distance in weights after step 169, as a share of their length (geometric mean over seeds):

| copy | from 30 | from 70 | from 100 | from 140 |
|---|---|---|---|---|
| live | 0.96% | 0.79% | 0.49% | 0.00% |
| replay | 0.49% | 0.03% | 0.00% | 0.00% |
