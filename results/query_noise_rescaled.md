# Query reliability against the number of query prompts

Written by `scripts/query_noise.py`; do not edit by hand.

Policy `runs/sft/rescaled/policy.pt`. 136 rollouts with a nonzero advantage, from 7 GRPO steps of the combined arm (seed 1000); 1024 query prompts per behavior. Each cell is the rank agreement, on the Pearson scale, of two disjoint query sets of n prompts, averaged over 200 random draws of the two sets; in brackets, Spearman-Brown's prediction from n = 1. A method's correlation with truth is attenuated by the square root of this.

The queries use {'L': 64, 'D1': 64, 'D2': 512, 'N': 64} prompts now. Prompts needed is the smallest measured n reaching 0.95; a dash means none of the measured sizes did. The last column is the rank correlation, on the Pearson scale, of the absolute score on all prompts with the rollout's gradient norm: near one, the query's reliability is borrowed from gradient size and not from its behavior.

| behavior | estimator | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 | n=512 | needed | norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L | dot | 0.73 (0.73) | 0.81 (0.85) | 0.88 (0.92) | 0.93 (0.96) | 0.95 (0.98) | 0.97 (0.99) | 0.98 (0.99) | 0.99 (1.00) | 0.99 (1.00) | 1.00 (1.00) | 32 | 0.83 |
| L | cosine | 0.63 (0.63) | 0.71 (0.77) | 0.84 (0.87) | 0.91 (0.93) | 0.94 (0.96) | 0.97 (0.98) | 0.98 (0.99) | 0.99 (1.00) | 0.99 (1.00) | 1.00 (1.00) | 32 | 0.26 |
| L | adam | 0.53 (0.53) | 0.62 (0.69) | 0.74 (0.82) | 0.85 (0.90) | 0.89 (0.95) | 0.94 (0.97) | 0.97 (0.99) | 0.99 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 64 | 0.24 |
| D1 | dot | 0.88 (0.88) | 0.93 (0.94) | 0.97 (0.97) | 0.98 (0.98) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 4 | 0.53 |
| D1 | cosine | 0.89 (0.89) | 0.93 (0.94) | 0.96 (0.97) | 0.98 (0.98) | 0.99 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 4 | -0.51 |
| D1 | adam | 0.98 (0.98) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1 | 0.03 |
| D2 | dot | 0.20 (0.20) | 0.32 (0.33) | 0.53 (0.50) | 0.65 (0.66) | 0.78 (0.80) | 0.84 (0.89) | 0.90 (0.94) | 0.94 (0.97) | 0.97 (0.98) | 0.99 (0.99) | 256 | 0.85 |
| D2 | cosine | 0.22 (0.22) | 0.35 (0.36) | 0.57 (0.53) | 0.69 (0.69) | 0.83 (0.82) | 0.89 (0.90) | 0.94 (0.95) | 0.97 (0.97) | 0.98 (0.99) | 0.99 (0.99) | 128 | 0.47 |
| D2 | adam | 0.16 (0.16) | 0.26 (0.28) | 0.38 (0.43) | 0.50 (0.60) | 0.68 (0.75) | 0.77 (0.86) | 0.85 (0.92) | 0.89 (0.96) | 0.93 (0.98) | 0.96 (0.99) | 512 | 0.59 |
| N | dot | 0.84 (0.84) | 0.89 (0.92) | 0.93 (0.96) | 0.96 (0.98) | 0.97 (0.99) | 0.99 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 8 | 0.41 |
| N | cosine | 0.95 (0.95) | 0.97 (0.98) | 0.99 (0.99) | 0.99 (0.99) | 0.99 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1 | -0.63 |
| N | adam | 0.99 (0.99) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1 | -0.12 |

Counts in use, checked on unrounded values (decision 23):

- L, 64: unchanged
- D1, 64: unchanged
- D2, 512: unchanged
- N, 64: unchanged
