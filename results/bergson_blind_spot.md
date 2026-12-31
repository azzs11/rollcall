# What Bergson's hooks cannot see

Written by `scripts/bergson_blind_spot.py`; do not edit by hand.

Policy `runs/sft/rescaled/policy.pt`, 136 rollouts with a nonzero advantage from the combined arm. Unseen blocks (embeddings, output layer, norms): 2,101,504 of 6,817,024 parameters. Unseen share is the variance across rollouts of the unseen part of the score over the variance of the whole score (the two parts can covary, so shares need not add to one). Rank is the Pearson-scale rank correlation of the seen part alone with the whole score; top 8 is the overlap of the two top-8 sets.

| behavior | score | unseen share | rank, seen vs whole | top 8 overlap |
|---|---|---|---|---|
| L | dot | 0.00 | 0.96 | 0.88 |
| L | adam | 0.03 | 0.99 | 1.00 |
| D1 | dot | 0.79 | 0.87 | 0.62 |
| D1 | adam | 0.73 | 0.88 | 0.50 |
| D2 | dot | 0.01 | 0.98 | 0.88 |
| D2 | adam | 0.05 | 0.97 | 0.88 |
| N | dot | 0.51 | 0.81 | 0.75 |
| N | adam | 0.43 | 0.95 | 0.75 |
