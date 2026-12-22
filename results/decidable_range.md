<!-- written by scripts/decidable.py; never edited by hand -->
60 simulations per row; 100 rollouts per seed, 6 reruns, 10 steps per seed; 95% intervals resample whole steps. 'below' and 'above' are the shares of simulations whose interval lies wholly below or above 0.3, for split-half / variance components / rerun pairs, then the joint rules split-half + VC / rerun pairs + VC (both intervals on the same side). 'covers' is the share containing the estimator's own estimand: the variance ratio for variance components, the population rank reliability (column 'rank') for the other two.

### planned (3 x 100 items), gaussian, step-shared signal 0.0

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.098 | 100% / 100% / 100% / 100% / 100% | 0% / 0% / 0% / 0% / 0% | 93% / 92% / 90% |
| 0.2 | 0.199 | 97% / 97% / 98% / 95% / 97% | 0% / 0% / 0% / 0% / 0% | 92% / 90% / 90% |
| 0.25 | 0.249 | 57% / 63% / 67% / 53% / 58% | 0% / 0% / 0% / 0% / 0% | 95% / 90% / 90% |
| 0.3 | 0.299 | 3% / 5% / 5% / 2% / 5% | 2% / 5% / 3% / 2% / 3% | 95% / 90% / 92% |
| 0.4 | 0.399 | 0% / 0% / 0% / 0% / 0% | 85% / 97% / 93% / 85% / 93% | 93% / 92% / 90% |
| 0.5 | 0.499 | 0% / 0% / 0% / 0% / 0% | 100% / 100% / 100% / 100% / 100% | 92% / 92% / 90% |

### planned (3 x 100 items), gaussian, step-shared signal 0.3

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.098 | 100% / 100% / 100% / 100% / 100% | 0% / 0% / 0% / 0% / 0% | 95% / 97% / 92% |
| 0.2 | 0.198 | 97% / 97% / 95% / 97% / 95% | 0% / 0% / 0% / 0% / 0% | 92% / 95% / 95% |
| 0.25 | 0.248 | 42% / 57% / 55% / 42% / 52% | 0% / 0% / 0% / 0% / 0% | 92% / 95% / 95% |
| 0.3 | 0.298 | 7% / 7% / 7% / 3% / 5% | 0% / 0% / 0% / 0% / 0% | 93% / 93% / 93% |
| 0.4 | 0.399 | 0% / 0% / 0% / 0% / 0% | 80% / 88% / 82% / 80% / 82% | 95% / 93% / 92% |
| 0.5 | 0.499 | 0% / 0% / 0% / 0% / 0% | 100% / 100% / 100% / 100% / 100% | 92% / 93% / 93% |

### planned (3 x 100 items), student t, 3 df, step-shared signal 0.0

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.130 | 100% / 93% / 100% / 93% / 93% | 0% / 0% / 0% / 0% / 0% | 73% / 92% / 90% |
| 0.2 | 0.231 | 100% / 72% / 67% / 72% / 55% | 0% / 0% / 0% / 0% / 0% | 52% / 90% / 90% |
| 0.25 | 0.277 | 82% / 37% / 12% / 35% / 10% | 0% / 0% / 0% / 0% / 0% | 50% / 92% / 93% |
| 0.3 | 0.321 | 33% / 10% / 2% / 5% / 2% | 0% / 0% / 5% / 0% / 0% | 43% / 90% / 93% |
| 0.4 | 0.405 | 2% / 0% / 0% / 0% / 0% | 10% / 42% / 88% / 7% / 42% | 38% / 90% / 95% |
| 0.5 | 0.487 | 0% / 0% / 0% / 0% / 0% | 87% / 87% / 100% / 83% / 87% | 38% / 92% / 95% |

### planned (3 x 100 items), student t, 3 df, step-shared signal 0.3

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.139 | 100% / 98% / 100% / 98% / 98% | 0% / 0% / 0% / 0% / 0% | 63% / 93% / 95% |
| 0.2 | 0.247 | 95% / 85% / 48% / 83% / 45% | 0% / 0% / 0% / 0% / 0% | 45% / 87% / 95% |
| 0.25 | 0.295 | 62% / 37% / 8% / 30% / 7% | 0% / 0% / 0% / 0% / 0% | 42% / 87% / 95% |
| 0.3 | 0.342 | 18% / 13% / 2% / 10% / 2% | 0% / 0% / 10% / 0% / 0% | 42% / 87% / 93% |
| 0.4 | 0.430 | 0% / 0% / 0% / 0% / 0% | 17% / 23% / 95% / 15% / 23% | 42% / 83% / 93% |
| 0.5 | 0.514 | 0% / 0% / 0% / 0% / 0% | 88% / 80% / 100% / 77% / 80% | 47% / 80% / 92% |

### one dev seed (1 x 100 items), gaussian, step-shared signal 0.0

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.098 | 100% / 100% / 100% / 100% / 100% | 0% / 0% / 0% / 0% / 0% | 95% / 90% / 93% |
| 0.2 | 0.199 | 53% / 72% / 68% / 52% / 65% | 0% / 0% / 0% / 0% / 0% | 97% / 80% / 90% |
| 0.25 | 0.249 | 25% / 37% / 30% / 23% / 30% | 0% / 0% / 0% / 0% / 0% | 92% / 77% / 83% |
| 0.3 | 0.299 | 3% / 18% / 13% / 3% / 13% | 5% / 5% / 5% / 3% / 3% | 92% / 77% / 82% |
| 0.4 | 0.399 | 0% / 0% / 0% / 0% / 0% | 47% / 48% / 48% / 43% / 45% | 85% / 77% / 83% |
| 0.5 | 0.499 | 0% / 0% / 0% / 0% / 0% | 93% / 97% / 95% / 93% / 95% | 85% / 75% / 87% |

### one dev seed (1 x 100 items), gaussian, step-shared signal 0.3

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.098 | 100% / 100% / 100% / 100% / 100% | 0% / 0% / 0% / 0% / 0% | 90% / 85% / 88% |
| 0.2 | 0.198 | 62% / 80% / 72% / 60% / 72% | 0% / 0% / 0% / 0% / 0% | 90% / 83% / 90% |
| 0.25 | 0.248 | 32% / 40% / 40% / 30% / 40% | 0% / 0% / 0% / 0% / 0% | 90% / 82% / 83% |
| 0.3 | 0.298 | 8% / 17% / 13% / 7% / 13% | 3% / 2% / 2% / 2% / 2% | 88% / 82% / 85% |
| 0.4 | 0.399 | 0% / 0% / 0% / 0% / 0% | 37% / 40% / 33% / 33% / 32% | 87% / 80% / 87% |
| 0.5 | 0.499 | 0% / 0% / 0% / 0% / 0% | 87% / 88% / 88% / 83% / 85% | 87% / 80% / 83% |

### one dev seed (1 x 100 items), student t, 3 df, step-shared signal 0.0

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.130 | 100% / 90% / 95% / 90% / 90% | 0% / 0% / 0% / 0% / 0% | 87% / 87% / 83% |
| 0.2 | 0.231 | 77% / 62% / 32% / 53% / 28% | 0% / 0% / 0% / 0% / 0% | 73% / 87% / 85% |
| 0.25 | 0.277 | 43% / 32% / 15% / 22% / 13% | 0% / 2% / 5% / 0% / 2% | 75% / 88% / 83% |
| 0.3 | 0.321 | 17% / 10% / 2% / 8% / 2% | 2% / 2% / 10% / 2% / 2% | 72% / 88% / 85% |
| 0.4 | 0.405 | 0% / 2% / 0% / 0% / 0% | 8% / 17% / 35% / 5% / 15% | 62% / 82% / 83% |
| 0.5 | 0.487 | 0% / 0% / 0% / 0% / 0% | 38% / 40% / 90% / 25% / 40% | 60% / 83% / 85% |

### one dev seed (1 x 100 items), student t, 3 df, step-shared signal 0.3

| variance ratio | rank | below | above | covers |
|---|---|---|---|---|
| 0.1 | 0.139 | 95% / 93% / 92% / 92% / 88% | 0% / 0% / 0% / 0% / 0% | 77% / 87% / 85% |
| 0.2 | 0.247 | 55% / 60% / 37% / 43% / 35% | 0% / 0% / 0% / 0% / 0% | 67% / 83% / 85% |
| 0.25 | 0.295 | 40% / 38% / 12% / 25% / 10% | 0% / 0% / 3% / 0% / 0% | 62% / 82% / 85% |
| 0.3 | 0.342 | 17% / 15% / 5% / 10% / 3% | 0% / 2% / 5% / 0% / 2% | 62% / 83% / 87% |
| 0.4 | 0.430 | 0% / 2% / 0% / 0% / 0% | 12% / 12% / 30% / 5% / 8% | 62% / 80% / 87% |
| 0.5 | 0.514 | 0% / 0% / 0% / 0% / 0% | 30% / 40% / 78% / 25% / 40% | 67% / 82% / 83% |

## Joint rules at the boundary, planned design (3 x 100 items)

400 further simulations per row, variance ratio 0.3. 'false support' is the share where both intervals of a rule lie wholly below the threshold. Under heavy tails the population rank reliability is above the variance ratio, so at a variance ratio of 0.3 both estimands are at or above it and every 'support' is wrong. Upper is a 95% Wilson bound. A rule passes a row if false support is at most 5%.

| truth | step-shared | rank reliability | alone: split-half / variance components / rerun pairs | rule | false support | upper | verdict |
|---|---|---|---|---|---|---|---|
| gaussian | 0.0 | 0.299 | 3.0% / 4.5% / 4.2% | split-half + VC | 1.5% | 3.2% | pass |
| gaussian | 0.0 | 0.299 | 3.0% / 4.5% / 4.2% | rerun pairs + VC | 3.5% | 5.8% | pass |
| gaussian | 0.3 | 0.298 | 4.5% / 6.2% / 5.8% | split-half + VC | 2.8% | 4.9% | pass |
| gaussian | 0.3 | 0.298 | 4.5% / 6.2% / 5.8% | rerun pairs + VC | 4.5% | 7.0% | pass |
| student t, 3 df | 0.0 | 0.321 | 41.2% / 12.2% / 1.0% | split-half + VC | 10.0% | 13.3% | FAIL |
| student t, 3 df | 0.0 | 0.321 | 41.2% / 12.2% / 1.0% | rerun pairs + VC | 0.8% | 2.2% | pass |
| student t, 3 df | 0.3 | 0.342 | 21.5% / 12.8% / 0.5% | split-half + VC | 8.5% | 11.6% | FAIL |
| student t, 3 df | 0.3 | 0.342 | 21.5% / 12.8% / 0.5% | rerun pairs + VC | 0.2% | 1.4% | pass |
