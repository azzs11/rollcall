# Query reliability against the number of query prompts

Written by `scripts/query_noise.py`; do not edit by hand.

Policy `runs/sft/main/policy.pt`. 120 rollouts with a nonzero advantage, from 16 GRPO steps of the combined arm (seed 1000); 512 query prompts per behavior. Each cell is the rank agreement, on the Pearson scale, of two disjoint query sets of n prompts, averaged over 200 random draws of the two sets; in brackets, Spearman-Brown's prediction from n = 1. A method's correlation with truth is attenuated by the square root of this.

The queries use 64 prompts now. Prompts needed is the smallest measured n reaching 0.95; a dash means none of the measured sizes did. The last column is the rank correlation, on the Pearson scale, of the absolute score on all prompts with the rollout's gradient norm: near one, the query's reliability is borrowed from gradient size and not from its behavior.

| behavior | estimator | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 | needed | norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L | dot | 0.76 (0.76) | 0.85 (0.86) | 0.92 (0.93) | 0.96 (0.96) | 0.97 (0.98) | 0.98 (0.99) | 0.99 (1.00) | 0.99 (1.00) | 1.00 (1.00) | 8 | 0.50 |
| L | cosine | 0.77 (0.77) | 0.84 (0.87) | 0.91 (0.93) | 0.95 (0.96) | 0.97 (0.98) | 0.98 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 16 | 0.22 |
| L | adam | 0.60 (0.60) | 0.74 (0.75) | 0.81 (0.86) | 0.89 (0.92) | 0.93 (0.96) | 0.95 (0.98) | 0.97 (0.99) | 0.98 (0.99) | 0.99 (1.00) | 32 | 0.51 |
| D1 | dot | 0.86 (0.86) | 0.92 (0.93) | 0.96 (0.96) | 0.98 (0.98) | 0.99 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 4 | 0.50 |
| D1 | cosine | 0.92 (0.92) | 0.96 (0.96) | 0.98 (0.98) | 0.99 (0.99) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 2 | -0.40 |
| D1 | adam | 0.94 (0.94) | 0.97 (0.97) | 0.98 (0.98) | 0.99 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 2 | 0.67 |
| D2 | dot | 0.16 (0.16) | 0.25 (0.27) | 0.39 (0.43) | 0.58 (0.60) | 0.74 (0.75) | 0.83 (0.86) | 0.90 (0.92) | 0.95 (0.96) | 0.98 (0.98) | 128 | 0.65 |
| D2 | cosine | 0.17 (0.17) | 0.26 (0.29) | 0.40 (0.45) | 0.61 (0.63) | 0.77 (0.77) | 0.86 (0.87) | 0.92 (0.93) | 0.96 (0.96) | 0.98 (0.98) | 128 | 0.14 |
| D2 | adam | 0.12 (0.12) | 0.22 (0.21) | 0.33 (0.35) | 0.50 (0.52) | 0.66 (0.69) | 0.76 (0.81) | 0.84 (0.90) | 0.91 (0.95) | 0.95 (0.97) | - | 0.71 |
| N | dot | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1 | 0.56 |
| N | cosine | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1 | -0.23 |
| N | adam | 0.99 (0.99) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1 | 0.60 |
