<!-- written by scripts/pay_off_decay.py; never edited by hand -->
# How fast D1 goes once its pay stops

**Exploratory: no reading was committed for this.** D1's level is its score above the starting policy, mean over seeds, in runs that were never paused. Pay stops after step 109 in W2's arm e and after step 169 in the others. All of these runs lost part of the task early.

| runs | seeds | steps since pay stopped | level | share of the level when pay stopped |
|---|---|---|---|---|
| gate 1 | 6 | 0 | 0.156 |  |
| gate 1 | 6 | 30 | 0.047 | 0.30 [0.23, 0.37] |
| decision 35 | 8 | 0 | 0.170 |  |
| decision 35 | 8 | 30 | 0.051 | 0.30 [0.24, 0.36] |
| decision 45 | 8 | 0 | 0.153 |  |
| decision 45 | 8 | 30 | 0.042 | 0.28 [0.21, 0.37] |
| W2, arm e | 32 | 0 | 0.147 |  |
| W2, arm e | 32 | 10 | 0.107 | 0.72 [0.68, 0.77] |
| W2, arm e | 32 | 20 | 0.063 | 0.43 [0.39, 0.47] |
| W2, arm e | 32 | 30 | 0.040 | 0.27 [0.24, 0.31] |

Between two delays in W2's arm e, which is what decision 49's rule asks for (at least 0.50):

| from | to | share kept |
|---|---|---|
| 10 | 20 | 0.59 [0.55, 0.62] |
| 10 | 30 | 0.38 [0.34, 0.42] |
| 20 | 30 | 0.65 [0.60, 0.69] |
