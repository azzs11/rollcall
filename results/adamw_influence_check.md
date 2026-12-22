<!-- written by scripts/adamw_influence_check.py; never edited by hand -->
Six rollouts per toy, masked at step 30, forty further steps on fresh batches. Correlation with masked retraining, and the least-squares slope of measured on predicted.

| toy | estimator | correlation | slope |
|---|---|---|---|
| 0 | AdamW-influence, exact H | 0.997 | 1.03 |
| 0 | AdamW-influence, GGN H | 0.994 | 1.05 |
| 0 | AdamW-influence, H = 0 | 0.995 | 1.05 |
| 0 | decision 19, q at final | 0.984 | 1.05 |
| 0 | decision 19, q at t* | 0.991 | 1.13 |
| 100 | AdamW-influence, exact H | 0.999 | 0.973 |
| 100 | AdamW-influence, GGN H | 0.985 | 0.844 |
| 100 | AdamW-influence, H = 0 | 0.985 | 0.844 |
| 100 | decision 19, q at final | 0.990 | 0.817 |
| 100 | decision 19, q at t* | 0.988 | 0.829 |
| 200 | AdamW-influence, exact H | 0.994 | 1.04 |
| 200 | AdamW-influence, GGN H | 0.990 | 1.08 |
| 200 | AdamW-influence, H = 0 | 0.990 | 1.08 |
| 200 | decision 19, q at final | 0.995 | 0.963 |
| 200 | decision 19, q at t* | 0.996 | 1.01 |
| repeated | AdamW-influence, exact H | 0.960 | 1.09 |
| repeated | AdamW-influence, GGN H | 0.834 | 0.705 |
| repeated | AdamW-influence, H = 0 | 0.840 | 0.698 |
| repeated | decision 19, q at final | 0.991 | 0.776 |
| repeated | decision 19, q at t* | 0.993 | 0.753 |
