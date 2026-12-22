<!-- written by `rollcall gate 0`; edit configs/budget.toml, not this file -->
Machine time available: 286 hours. Counts are provisional (configs/budget.toml).

| shape | vocab | parameters | step alone (s) | best parallel | machine steps/s | hours needed | repeats on CPU | fits |
|---|---|---|---|---|---|---|---|---|
| w192-l6 | 2048 | 3.4M | 0.77 | 6x1 | 3.22 | 298 | yes | no |
| w192-l6 | 4096 | 4.2M | 0.80 | 6x1 | 2.49 | 384 | yes | no |
| w256-l6 | 2048 | 5.8M | 1.02 | 6x1 | 1.91 | 498 | yes | no |
| w256-l6 | 4096 | 6.8M | 1.26 | 6x1 | 1.80 | 533 | yes | no |
| w384-l6 | 2048 | 12.2M | 1.80 | 3x3 | 1.06 | 910 | yes | no |
| w384-l6 | 4096 | 13.8M | 1.73 | 4x1 | 0.89 | 1078 | yes | no |
| w512-l6 | 2048 | 21.0M | 2.19 | 4x1 | 0.67 | 1447 | yes | no |
| w512-l6 | 4096 | 23.1M | 2.20 | 3x3 | 0.64 | 1512 | yes | no |
| w512-l10 | 2048 | 33.6M | 3.89 | 2x2 | 0.33 | 2923 | yes | no |
| w512-l10 | 4096 | 35.7M | 3.58 | 3x3 | 0.38 | 2586 | yes | no |
