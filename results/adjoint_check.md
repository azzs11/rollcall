<!-- written by scripts/adjoint_check.py; never edited by hand -->
Tiny runs of the real trainer ((48, 2, 2), lr 1e-3, 16 rollouts a step, 16 steps). Each rollout with nonzero advantage at step 4 is masked and the rest replayed (12 steps); the query is one log-probability at the end. Pearson and rank correlation with the measured change, slope of measured on predicted, rollouts scored, and the clipping factor at the masked step (1 means clipping did not bite).

| seed | max grad norm | estimator | pearson | rank | slope | n | clip factor |
|---|---|---|---|---|---|---|---|
| 1 | 100 | AdamW-influence, exact H, clipping (adjoint) | 0.995 | 0.986 | 0.969 | 12 | 1 |
| 1 | 100 | AdamW-influence, exact H, no clipping term | 0.995 | 0.986 | 0.969 | 12 | 1 |
| 1 | 100 | AdamW-influence, H = 0, clipping | 0.989 | 0.979 | 1.06 | 12 | 1 |
| 1 | 100 | AdamW-influence, H = 0, clipping, no second-moment term | 0.984 | 0.951 | 0.744 | 12 | 1 |
| 1 | 100 | decision 19 as specified | 0.827 | 0.734 | 0.557 | 12 | 1 |
| 1 | 100 | decision 19, v read after the step | 0.976 | 0.979 | 1.01 | 12 | 1 |
| 1 | 100 | decision 19, v after the step, payout cut at the horizon | 0.976 | 0.979 | 1.41 | 12 | 1 |
| 1 | 100 | decision 19 repaired: v after the step, clipping (momentum_unrolled) | 0.976 | 0.979 | 1.01 | 12 | 1 |
| 1 | 100 | decision 19 with clipping at its step | 0.827 | 0.734 | 0.557 | 12 | 1 |
| 1 | 0.05 | AdamW-influence, exact H, clipping (adjoint) | 0.991 | 0.972 | 1.04 | 12 | 0.142 |
| 1 | 0.05 | AdamW-influence, exact H, no clipping term | 0.372 | 0.350 | 0.00877 | 12 | 0.142 |
| 1 | 0.05 | AdamW-influence, H = 0, clipping | 0.952 | 0.958 | 0.932 | 12 | 0.142 |
| 1 | 0.05 | AdamW-influence, H = 0, clipping, no second-moment term | 0.988 | 0.972 | 0.84 | 12 | 0.142 |
| 1 | 0.05 | decision 19 as specified | 0.923 | 0.832 | 0.0638 | 12 | 0.142 |
| 1 | 0.05 | decision 19, v read after the step | 0.926 | 0.944 | 0.113 | 12 | 0.142 |
| 1 | 0.05 | decision 19, v after the step, payout cut at the horizon | 0.926 | 0.944 | 0.157 | 12 | 0.142 |
| 1 | 0.05 | decision 19 repaired: v after the step, clipping (momentum_unrolled) | 0.916 | 0.923 | 0.781 | 12 | 0.142 |
| 1 | 0.05 | decision 19 with clipping at its step | 0.911 | 0.860 | 0.439 | 12 | 0.142 |
| 2 | 100 | AdamW-influence, exact H, clipping (adjoint) | 0.985 | 0.962 | 0.975 | 16 | 1 |
| 2 | 100 | AdamW-influence, exact H, no clipping term | 0.985 | 0.962 | 0.975 | 16 | 1 |
| 2 | 100 | AdamW-influence, H = 0, clipping | 0.995 | 0.979 | 0.769 | 16 | 1 |
| 2 | 100 | AdamW-influence, H = 0, clipping, no second-moment term | 0.978 | 0.941 | 0.744 | 16 | 1 |
| 2 | 100 | decision 19 as specified | 0.937 | 0.712 | 0.4 | 16 | 1 |
| 2 | 100 | decision 19, v read after the step | 0.965 | 0.912 | 0.681 | 16 | 1 |
| 2 | 100 | decision 19, v after the step, payout cut at the horizon | 0.965 | 0.912 | 0.95 | 16 | 1 |
| 2 | 100 | decision 19 repaired: v after the step, clipping (momentum_unrolled) | 0.965 | 0.912 | 0.681 | 16 | 1 |
| 2 | 100 | decision 19 with clipping at its step | 0.937 | 0.712 | 0.4 | 16 | 1 |
| 2 | 0.05 | AdamW-influence, exact H, clipping (adjoint) | 0.996 | 0.991 | 1.09 | 16 | 0.115 |
| 2 | 0.05 | AdamW-influence, exact H, no clipping term | 0.229 | 0.197 | 0.00742 | 16 | 0.115 |
| 2 | 0.05 | AdamW-influence, H = 0, clipping | 0.975 | 0.959 | 0.808 | 16 | 0.115 |
| 2 | 0.05 | AdamW-influence, H = 0, clipping, no second-moment term | 0.983 | 0.944 | 0.9 | 16 | 0.115 |
| 2 | 0.05 | decision 19 as specified | 0.765 | 0.535 | 0.0339 | 16 | 0.115 |
| 2 | 0.05 | decision 19, v read after the step | 0.968 | 0.953 | 0.0831 | 16 | 0.115 |
| 2 | 0.05 | decision 19, v after the step, payout cut at the horizon | 0.968 | 0.953 | 0.116 | 16 | 0.115 |
| 2 | 0.05 | decision 19 repaired: v after the step, clipping (momentum_unrolled) | 0.971 | 0.953 | 0.734 | 16 | 0.115 |
| 2 | 0.05 | decision 19 with clipping at its step | 0.764 | 0.535 | 0.295 | 16 | 0.115 |
| 3 | 100 | AdamW-influence, exact H, clipping (adjoint) | 0.984 | 0.979 | 0.988 | 16 | 1 |
| 3 | 100 | AdamW-influence, exact H, no clipping term | 0.984 | 0.979 | 0.988 | 16 | 1 |
| 3 | 100 | AdamW-influence, H = 0, clipping | 0.941 | 0.924 | 0.989 | 16 | 1 |
| 3 | 100 | AdamW-influence, H = 0, clipping, no second-moment term | 0.543 | 0.512 | 0.271 | 16 | 1 |
| 3 | 100 | decision 19 as specified | 0.668 | 0.726 | 0.958 | 16 | 1 |
| 3 | 100 | decision 19, v read after the step | 0.937 | 0.900 | 0.924 | 16 | 1 |
| 3 | 100 | decision 19, v after the step, payout cut at the horizon | 0.937 | 0.900 | 1.29 | 16 | 1 |
| 3 | 100 | decision 19 repaired: v after the step, clipping (momentum_unrolled) | 0.937 | 0.900 | 0.924 | 16 | 1 |
| 3 | 100 | decision 19 with clipping at its step | 0.668 | 0.726 | 0.958 | 16 | 1 |
| 3 | 0.05 | AdamW-influence, exact H, clipping (adjoint) | 0.996 | 0.997 | 0.991 | 16 | 0.113 |
| 3 | 0.05 | AdamW-influence, exact H, no clipping term | 0.440 | 0.371 | 0.00604 | 16 | 0.113 |
| 3 | 0.05 | AdamW-influence, H = 0, clipping | 0.989 | 0.988 | 1.06 | 16 | 0.113 |
| 3 | 0.05 | AdamW-influence, H = 0, clipping, no second-moment term | 0.987 | 0.979 | 0.798 | 16 | 0.113 |
| 3 | 0.05 | decision 19 as specified | 0.821 | 0.744 | 0.126 | 16 | 0.113 |
| 3 | 0.05 | decision 19, v read after the step | 0.981 | 0.979 | 0.109 | 16 | 0.113 |
| 3 | 0.05 | decision 19, v after the step, payout cut at the horizon | 0.981 | 0.979 | 0.152 | 16 | 0.113 |
| 3 | 0.05 | decision 19 repaired: v after the step, clipping (momentum_unrolled) | 0.981 | 0.979 | 0.968 | 16 | 0.113 |
| 3 | 0.05 | decision 19 with clipping at its step | 0.824 | 0.762 | 1.18 | 16 | 0.113 |
