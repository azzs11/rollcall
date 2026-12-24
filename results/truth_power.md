<!-- written by scripts/truth_power.py; never edited by hand -->
2000 simulated studies per cell. Rows: items, reruns. Columns: true single-rerun reliability.

A1, chance the interval's top falls below 0.3, and in brackets the median interval width:

| items | reruns | true 0.15 | true 0.25 | true 0.30 |
|---|---|---|---|---|
| 150 | 6 | 0.89 (0.17) | 0.16 (0.20) | 0.02 (0.21) |
| 177 | 6 | 0.92 (0.16) | 0.18 (0.18) | 0.02 (0.19) |
| 200 | 6 | 0.95 (0.15) | 0.20 (0.17) | 0.03 (0.18) |
| 213 | 6 | 0.96 (0.14) | 0.22 (0.17) | 0.03 (0.17) |
| 246 | 6 | 0.98 (0.13) | 0.24 (0.15) | 0.03 (0.16) |
| 300 | 6 | 0.99 (0.12) | 0.29 (0.14) | 0.03 (0.15) |
| 600 | 6 | 1.00 (0.09) | 0.50 (0.10) | 0.02 (0.10) |
| 300 | 4 | 0.97 (0.15) | 0.21 (0.16) | 0.03 (0.16) |

A2, chance the interval's bottom clears 0.2:

| subsets | reruns | true 0.30 | true 0.45 |
|---|---|---|---|
| 150 | 8 | 0.54 | 1.00 |
| 300 | 8 | 0.85 | 1.00 |
| 300 | 16 | 0.93 | 1.00 |

A1's curve for the adopted design (300 items per behavior, 6 reruns): the chance the interval lies wholly below 0.3 (decided low) or wholly above it (decided high).

| true reliability | decided low | decided high | not decided |
|---|---|---|---|
| 0.050 | 1.00 | 0.00 | 0.00 |
| 0.075 | 1.00 | 0.00 | 0.00 |
| 0.100 | 1.00 | 0.00 | 0.00 |
| 0.125 | 1.00 | 0.00 | 0.00 |
| 0.150 | 0.99 | 0.00 | 0.01 |
| 0.175 | 0.96 | 0.00 | 0.04 |
| 0.200 | 0.82 | 0.00 | 0.18 |
| 0.225 | 0.55 | 0.00 | 0.45 |
| 0.250 | 0.28 | 0.00 | 0.72 |
| 0.275 | 0.09 | 0.00 | 0.90 |
| 0.300 | 0.02 | 0.02 | 0.96 |
| 0.325 | 0.00 | 0.08 | 0.92 |
| 0.350 | 0.00 | 0.25 | 0.75 |
| 0.375 | 0.00 | 0.48 | 0.52 |
| 0.400 | 0.00 | 0.74 | 0.26 |
| 0.425 | 0.00 | 0.91 | 0.09 |
| 0.450 | 0.00 | 0.97 | 0.03 |
| 0.475 | 0.00 | 0.99 | 0.01 |
| 0.500 | 0.00 | 1.00 | 0.00 |
| 0.525 | 0.00 | 1.00 | 0.00 |
| 0.550 | 0.00 | 1.00 | 0.00 |
| 0.575 | 0.00 | 1.00 | 0.00 |
| 0.600 | 0.00 | 1.00 | 0.00 |

A1 decides at least 90% of the time when the true single-rerun reliability is at most 0.175 (decided low) or at least 0.425 (decided high), on this grid of 0.025. Between the two it may not decide.
