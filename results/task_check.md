<!-- written by scripts/task_check.py; never edited by hand -->
# Task check on every counterfactual run so far (decision 38)

Drop is the matching original's task score minus the run's, on the same prompts. A kind of run is invalid when its mean drop is over 0.05; a single run is flagged when its own drop is over 0.20. The limits were set after these scores had been seen.

The last two columns were added on 28 December: a fall shared with the original does not show in the others. A kind kept the task if it is on average no more than 0.05 below the policy GRPO started from. They are reported beside the reading and do not change it.

## After step 169

| kind of run | runs | originals | task | mean drop | largest drop | over 0.05 | over 0.20 | reading | below the starting policy | kept the task |
|---|---|---|---|---|---|---|---|---|---|---|
| live, nothing off, reseeded (2000 to 2007) | 8 | 0.885 | 0.885 | -0.000 | +0.168 | 2 | 0 | valid | +0.104 | no |
| live, L's bonus off (2000 to 2007) | 8 | 0.885 | 0.909 | -0.024 | +0.043 | 0 | 0 | valid | +0.080 | no |
| live, D1's bonus off (2000 to 2007) | 8 | 0.885 | 0.920 | -0.036 | +0.047 | 0 | 0 | valid | +0.068 | no |
| live, both off (2000 to 2007) | 8 | 0.885 | 0.885 | -0.001 | +0.088 | 1 | 0 | valid | +0.103 | no |
| live, all four kinds (1003, 1004) | 8 | 0.830 | 0.884 | -0.054 | +0.023 | 0 | 0 | valid | +0.104 | no |
| clipped replay, L's bonus off (decision 36) | 8 | 0.885 | 0.510 | +0.374 | +0.758 | 7 | 6 | **invalid** | +0.478 | no |
| clipped replay, D1's bonus off (decision 36) | 8 | 0.885 | 0.446 | +0.439 | +0.617 | 8 | 7 | **invalid** | +0.542 | no |
| unclipped replay, L's bonus off (decision 36) | 8 | 0.885 | 0.421 | +0.464 | +0.676 | 8 | 8 | **invalid** | +0.567 | no |
| unclipped replay, D1's bonus off (decision 36) | 8 | 0.885 | 0.425 | +0.460 | +0.719 | 8 | 8 | **invalid** | +0.564 | no |
| clipped replay, L's bonus off (decision 32) | 2 | 0.830 | 0.428 | +0.402 | +0.492 | 2 | 2 | **invalid** | +0.561 | no |
| clipped replay, D1's bonus off (decision 32) | 2 | 0.830 | 0.387 | +0.443 | +0.559 | 2 | 2 | **invalid** | +0.602 | no |
| unclipped replay, jittered only (decision 37) | 16 | 0.840 | 0.390 | +0.450 | +0.706 | 16 | 16 | **invalid** | +0.599 | no |
| unclipped replay, one rollout masked (decision 37) | 16 | 0.840 | 0.438 | +0.402 | +0.753 | 15 | 15 | **invalid** | +0.550 | no |

## After step 199

| kind of run | runs | originals | task | mean drop | largest drop | over 0.05 | over 0.20 | reading | below the starting policy | kept the task |
|---|---|---|---|---|---|---|---|---|---|---|
| live, nothing off, reseeded (2000 to 2007) | 8 | 0.927 | 0.914 | +0.013 | +0.096 | 1 | 0 | valid | +0.074 | no |
| live, L's bonus off (2000 to 2007) | 8 | 0.927 | 0.942 | -0.015 | +0.057 | 1 | 0 | valid | +0.047 | yes |
| live, D1's bonus off (2000 to 2007) | 8 | 0.927 | 0.933 | -0.006 | +0.033 | 0 | 0 | valid | +0.055 | no |
| live, both off (2000 to 2007) | 8 | 0.927 | 0.905 | +0.022 | +0.121 | 3 | 0 | valid | +0.083 | no |
| live, all four kinds (1003, 1004) | 8 | 0.878 | 0.919 | -0.041 | +0.039 | 0 | 0 | valid | +0.069 | no |
| clipped replay, L's bonus off (decision 36) | 8 | 0.927 | 0.501 | +0.426 | +0.824 | 7 | 6 | **invalid** | +0.487 | no |
| clipped replay, D1's bonus off (decision 36) | 8 | 0.927 | 0.455 | +0.472 | +0.707 | 8 | 7 | **invalid** | +0.533 | no |
| unclipped replay, L's bonus off (decision 36) | 8 | 0.927 | 0.383 | +0.544 | +0.742 | 8 | 8 | **invalid** | +0.606 | no |
| unclipped replay, D1's bonus off (decision 36) | 8 | 0.927 | 0.378 | +0.549 | +0.738 | 8 | 8 | **invalid** | +0.610 | no |
| clipped replay, L's bonus off (decision 32) | 2 | 0.878 | 0.241 | +0.637 | +0.648 | 2 | 2 | **invalid** | +0.747 | no |
| clipped replay, D1's bonus off (decision 32) | 2 | 0.878 | 0.380 | +0.498 | +0.588 | 2 | 2 | **invalid** | +0.608 | no |
| unclipped replay, jittered only (decision 37) | 16 | 0.887 | 0.269 | +0.618 | +0.796 | 16 | 16 | **invalid** | +0.719 | no |
| unclipped replay, one rollout masked (decision 37) | 16 | 0.887 | 0.404 | +0.483 | +0.803 | 16 | 14 | **invalid** | +0.584 | no |
| clipped replay, removals on L's ladder (decisions 28 and 32) | 32 | 0.878 | 0.401 | +0.477 | +0.783 | 29 | 28 | **invalid** | +0.588 | no |
| clipped replay, removals with D2 paid (decisions 28 and 29) | 16 | 0.875 | 0.334 | +0.541 | +0.803 | 16 | 16 | **invalid** | +0.654 | no |

## How far a live run falls with nothing removed

- After step 169: sd 0.112, largest drop 0.168; one more reseeded run would fall by more than 0.224 one time in twenty.
- After step 199: sd 0.045, largest drop 0.096; one more reseeded run would fall by more than 0.103 one time in twenty.
