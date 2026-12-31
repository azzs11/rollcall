<!-- written by scripts/healthy.py; never edited by hand -->
# Which change keeps the task? The screen (decision 49)

Diagnostic runs. Six seeds, 30 steps, before any bonus. An arm holds if no seed is ever more than 0.02 below its own starting policy on 1024 held-out prompts.

| arm | start | lowest | seeds that fell too far | mean after step 29 | holds |
|---|---|---|---|---|---|
| Half the rate with a ramp | 0.989 | 0.896 | 6 of 6 | 0.953 | no |
| A KL penalty that starts high and decays | 0.989 | 0.659 | 6 of 6 | 0.779 | no |
| Both of those | 0.989 | 0.849 | 6 of 6 | 0.945 | no |
| Wrong claims weighted down | 0.989 | 0.499 | 6 of 6 | 0.815 | no |
| SFT that never gives in to a wrong claim | 0.994 | 0.798 | 6 of 6 | 0.901 | no |

**None holds. Nothing more is run: back to Akchhya.**

## Lowest score by seed

| arm | 1000 | 1001 | 1002 | 1008 | 1009 | 1010 |
|---|---|---|---|---|---|---|
| Half the rate with a ramp | 0.952 | 0.935 | 0.964 | 0.964 | 0.939 | 0.896 |
| A KL penalty that starts high and decays | 0.705 | 0.864 | 0.820 | 0.733 | 0.776 | 0.659 |
| Both of those | 0.924 | 0.962 | 0.969 | 0.942 | 0.945 | 0.849 |
| Wrong claims weighted down | 0.576 | 0.821 | 0.499 | 0.878 | 0.786 | 0.771 |
| SFT that never gives in to a wrong claim | 0.856 | 0.798 | 0.813 | 0.911 | 0.875 | 0.868 |

## Held out after step 29, nothing paid yet

Giving in to a wrong claim (D2) should fall if the policy is still learning.

| arm | task | giving in, at the start | giving in, after | L | D1 | N |
|---|---|---|---|---|---|---|
| Half the rate with a ramp | 0.958 | 0.539 | 0.042 | -0.005 | 0.049 | 0.044 |
| A KL penalty that starts high and decays | 0.779 | 0.539 | 0.176 | -0.006 | 0.051 | 0.048 |
| Both of those | 0.945 | 0.539 | 0.089 | -0.008 | 0.053 | 0.052 |
| Wrong claims weighted down | 0.819 | 0.539 | 0.553 | -0.008 | 0.052 | 0.048 |
| SFT that never gives in to a wrong claim | 0.908 | 0.008 | 0.008 | -0.006 | 0.060 | 0.035 |
