<!-- written by scripts/reruns_needed.py; never edited by hand -->
# Paired runs needed to resolve an effect

One paired run is a changed run and its reference on the same random draws. Resolved means the 95% t interval of the mean difference lies above zero. Sizes are in noise floors. Effects are taken as the same in every pair; if they differ from seed to seed, more runs are needed.

| effect, in floors | 80% of the time | 90% of the time |
|---|---|---|
| 5 | 3 | 3 |
| 4 | 3 | 3 |
| 3 | 4 | 4 |
| 2 | 5 | 5 |
| 1.5 | 6 | 7 |
| 1 | 10 | 13 |
| 0.75 | 16 | 21 |
| 0.5 | 34 | 44 |
| 0.25 | 128 | 171 |
| 0.1 | 787 | 1,053 |
| 0.05 | 3,142 | 4,205 |
| 0.025 | 12,559 | 16,812 |
| 0.01 | 78,489 | 105,075 |
| 0.005 | 313,956 | 420,297 |
| 0.001 | 7,848,880 | 10,507,424 |

## With the floor measured here

Floors are decision 39's, after step 169. The 70-step row is measured. The rows below it spread decision 35's whole effect evenly over what was paid, which is an assumption, so they are estimates.

| unit | behavior | effect | in floors | paired runs, 80% |
|---|---|---|---|---|
| 70 steps, 100 to 169 (measured) | L | 0.016 | 1.3 | 7 |
| 10 steps (even share) | L | 0.0028 | 0.23 | 145 |
| 1 step (even share) | L | 0.00028 | 0.023 | 14,269 |
| 1 paid rollout (even share) | L | 5.3e-05 | 0.0044 | 398,247 |
| 70 steps, 100 to 169 (measured) | D1 | 0.13 | 4.4 | 3 |
| 10 steps (even share) | D1 | 0.012 | 0.39 | 53 |
| 1 step (even share) | D1 | 0.0012 | 0.039 | 5,060 |
| 1 paid rollout (even share) | D1 | 5.5e-05 | 0.0018 | 2,367,135 |
