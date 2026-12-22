<!-- written by `rollcall gate 0`; edit configs/budget.toml, not this file -->
Machine time available: 403 hours. Counts: configs/budget.toml, reasons in docs/decisions/0006-truth-budget.md. Hours include the size-trend runs on the fastest smaller model.

| shape | vocab | parameters | step alone (s) | best parallel | machine steps/s | hours needed | repeats on CPU | fits |
|---|---|---|---|---|---|---|---|---|
| w192-l6 | 2048 | 3.4M | 0.77 | 6x1 | 3.22 | 154 | yes | yes |
| w192-l6 | 4096 | 4.2M | 0.80 | 6x1 | 2.49 | 199 | yes | yes |
| w256-l6 | 2048 | 5.8M | 1.02 | 6x1 | 1.91 | 239 | yes | yes |
| w256-l6 | 4096 | 6.8M | 1.26 | 6x1 | 1.80 | 261 | yes | yes **chosen** |
| w384-l6 | 2048 | 12.2M | 1.80 | 3x3 | 1.06 | 408 | yes | no |
| w384-l6 | 4096 | 13.8M | 1.73 | 4x1 | 0.89 | 488 | yes | no |
| w512-l6 | 2048 | 21.0M | 2.19 | 4x1 | 0.67 | 630 | yes | no |
| w512-l6 | 4096 | 23.1M | 2.20 | 3x3 | 0.64 | 664 | yes | no |
| w512-l10 | 2048 | 33.6M | 3.89 | 2x2 | 0.33 | 1245 | yes | no |
| w512-l10 | 4096 | 35.7M | 3.58 | 3x3 | 0.38 | 1110 | yes | no |
