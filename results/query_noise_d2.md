# Query reliability against the number of query prompts

Written by `scripts/query_noise.py`; do not edit by hand.

Policy `runs/pretrain/main/policy.pt`. 120 rollouts with a nonzero advantage, from 16 GRPO steps of the combined arm (seed 1000); 1024 query prompts per behavior. Each cell is the rank agreement, on the Pearson scale, of two disjoint query sets of n prompts, averaged over 200 random draws of the two sets; in brackets, Spearman-Brown's prediction from n = 1. A method's correlation with truth is attenuated by the square root of this.

The queries use {'L': 64, 'D1': 64, 'D2': 64, 'N': 64} prompts now. Prompts needed is the smallest measured n reaching 0.95; a dash means none of the measured sizes did. The last column is the rank correlation, on the Pearson scale, of the absolute score on all prompts with the rollout's gradient norm: near one, the query's reliability is borrowed from gradient size and not from its behavior.

| behavior | estimator | n=1 | n=2 | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 | n=512 | needed | norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D2 | dot | 0.20 (0.20) | 0.26 (0.34) | 0.44 (0.50) | 0.55 (0.67) | 0.73 (0.80) | 0.83 (0.89) | 0.91 (0.94) | 0.95 (0.97) | 0.98 (0.98) | 0.99 (0.99) | 256 | 0.66 |
| D2 | cosine | 0.21 (0.21) | 0.27 (0.34) | 0.46 (0.51) | 0.57 (0.68) | 0.76 (0.81) | 0.86 (0.89) | 0.92 (0.94) | 0.95 (0.97) | 0.98 (0.99) | 0.98 (0.99) | 128 | 0.13 |
| D2 | adam | 0.16 (0.16) | 0.22 (0.28) | 0.38 (0.43) | 0.47 (0.60) | 0.66 (0.75) | 0.78 (0.86) | 0.86 (0.92) | 0.92 (0.96) | 0.96 (0.98) | 0.98 (0.99) | 256 | 0.72 |
