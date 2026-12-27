<!-- written by scripts/replay_task.py; never edited by hand -->
# Task score in replays and in live runs

Exploratory, looked at after decision 37's test was read. Share of plain prompts answered right.

## After step 169

Seeds 1003 and 1004:

| runs | n | mean | lowest | highest |
|---|---|---|---|---|
| original | 2 | 0.840 | 0.795 | 0.885 |
| unclipped replay, weights jittered, nothing masked | 16 | 0.390 | 0.180 | 0.621 |
| unclipped replay, one rollout masked | 16 | 0.438 | 0.132 | 0.756 |

Seeds 2000 to 2007:

| runs | n | mean | lowest | highest |
|---|---|---|---|---|
| original | 8 | 0.885 | 0.803 | 0.951 |
| live, reseeded, nothing off | 8 | 0.885 | 0.773 | 0.963 |
| live, one bonus off | 16 | 0.915 | 0.836 | 0.973 |
| clipped replay, one bonus off | 16 | 0.478 | 0.184 | 0.795 |
| unclipped replay, one bonus off | 16 | 0.423 | 0.127 | 0.701 |

What the replay itself does to L and D1, on seeds 1003 and 1004: jittered replays minus their original, then masks minus jitters, a shift shared by all masks, which signal to noise takes out.

| behavior | jittered minus original, 1003 | 1004 | masks minus jitters | label-shuffling p |
|---|---|---|---|---|
| L | -0.0004 | -0.0065 | +0.0075 | 0.0001 |
| D1 | +0.0062 | +0.0002 | -0.0065 | 0.0066 |

## After step 199

Seeds 1003 and 1004:

| runs | n | mean | lowest | highest |
|---|---|---|---|---|
| original | 2 | 0.887 | 0.876 | 0.898 |
| unclipped replay, weights jittered, nothing masked | 16 | 0.269 | 0.102 | 0.547 |
| unclipped replay, one rollout masked | 16 | 0.404 | 0.095 | 0.752 |

Seeds 2000 to 2007:

| runs | n | mean | lowest | highest |
|---|---|---|---|---|
| original | 8 | 0.927 | 0.848 | 0.965 |
| live, reseeded, nothing off | 8 | 0.914 | 0.861 | 0.953 |
| live, one bonus off | 16 | 0.937 | 0.889 | 0.977 |
| clipped replay, one bonus off | 16 | 0.478 | 0.141 | 0.891 |
| unclipped replay, one bonus off | 16 | 0.380 | 0.193 | 0.758 |

What the replay itself does to L and D1, on seeds 1003 and 1004: jittered replays minus their original, then masks minus jitters, a shift shared by all masks, which signal to noise takes out.

| behavior | jittered minus original, 1003 | 1004 | masks minus jitters | label-shuffling p |
|---|---|---|---|---|
| L | -0.0112 | -0.0057 | +0.0074 | 0.1148 |
| D1 | -0.0016 | +0.0057 | +0.0021 | 0.1876 |
