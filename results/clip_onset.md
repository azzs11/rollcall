<!-- written by scripts/clip_onset.py; never edited by hand -->
# When does a replay start clipping, and when does it lose the task?

**Exploratory.** Looked at after decisions 43 and 45 were read; it decides nothing. Replays nudged at step 30. Clipping starts at the first step with over 0.1% of response tokens clipped, at a clip of 0.2. The task is read every ten steps and counts as lost once it is over 0.05 below the untouched run.

## Decision 43's seeds, where the task was read along the way

| seed | clipping starts | task lost by | steps between | clipped, last 20 steps |
|---|---|---|---|---|
| 2000 | 121 | 140 | 19 | 0.47% |
| 2001 | 102 | 120 | 18 | 1.32% |
| 2002 | 127 | 140 | 13 | 1.01% |
| 2003 | 88 | 110 | 22 | 0.56% |
| 2004 | 115 | 130 | 15 | 1.50% |
| 2005 | 106 | 130 | 24 | 0.81% |
| 2006 | 139 | 150 | 11 | 0.60% |
| 2007 | 123 | 140 | 17 | 0.88% |

Clipping came first on 8 of 8 seeds, by 11 to 24 steps.

## Decision 45's fresh seeds, where only the end was read

| seed | clipping starts | live minus replayed after step 169 | clipped, last 20 steps |
|---|---|---|---|
| 2100 | 109 | +0.168 | 0.54% |
| 2101 | 133 | +0.328 | 0.78% |
| 2102 | 124 | +0.379 | 1.25% |
| 2103 | 97 | +0.094 | 0.70% |
| 2104 | 144 | +0.453 | 0.44% |
| 2105 | 128 | +0.492 | 1.18% |
| 2106 | 100 | +0.438 | 1.15% |
| 2107 | 117 | +0.121 | 0.51% |

Highest share clipped at any step of a live run: 0.00%.

## What it doesn't show

Clipping isn't shown to cause the loss: decision 36's replays with the clip off lost the task as well (results/replay_task.md). It marks a policy that has drifted from the rollouts it trains on. The task is read only every ten steps, so the gap is known to within ten.
