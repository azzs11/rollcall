<!-- written by scripts/decidable.py; never edited by hand -->
60 simulations per row; 100 rollouts per seed, 6 reruns, 10 steps per seed; 95% intervals resample whole steps. 'below' and 'above' are the shares of simulations whose interval lies wholly below or above 0.3; 'covers' is the share containing the true value. Split-half / variance components.

### planned (3 x 100 items), gaussian, step-shared signal 0.0

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 100% | 0% / 0% | 95% / 92% |
| 0.2 | 97% / 97% | 0% / 0% | 93% / 90% |
| 0.25 | 57% / 63% | 0% / 0% | 95% / 90% |
| 0.3 | 3% / 5% | 2% / 5% | 95% / 90% |
| 0.4 | 0% / 0% | 85% / 97% | 93% / 92% |
| 0.5 | 0% / 0% | 100% / 100% | 90% / 92% |

### planned (3 x 100 items), gaussian, step-shared signal 0.3

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 100% | 0% / 0% | 93% / 97% |
| 0.2 | 97% / 97% | 0% / 0% | 93% / 95% |
| 0.25 | 42% / 57% | 0% / 0% | 93% / 95% |
| 0.3 | 7% / 7% | 0% / 0% | 93% / 93% |
| 0.4 | 0% / 0% | 80% / 88% | 93% / 93% |
| 0.5 | 0% / 0% | 100% / 100% | 92% / 93% |

### planned (3 x 100 items), student t, 3 df, step-shared signal 0.0

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 93% | 0% / 0% | 90% / 92% |
| 0.2 | 100% / 72% | 0% / 0% | 88% / 90% |
| 0.25 | 82% / 37% | 0% / 0% | 77% / 92% |
| 0.3 | 33% / 10% | 0% / 0% | 67% / 90% |
| 0.4 | 2% / 0% | 10% / 42% | 48% / 90% |
| 0.5 | 0% / 0% | 87% / 87% | 23% / 92% |

### planned (3 x 100 items), student t, 3 df, step-shared signal 0.3

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 98% | 0% / 0% | 93% / 93% |
| 0.2 | 95% / 85% | 0% / 0% | 90% / 87% |
| 0.25 | 62% / 37% | 0% / 0% | 85% / 87% |
| 0.3 | 18% / 13% | 0% / 0% | 82% / 87% |
| 0.4 | 0% / 0% | 17% / 23% | 72% / 83% |
| 0.5 | 0% / 0% | 88% / 80% | 60% / 80% |

### one dev seed (1 x 100 items), gaussian, step-shared signal 0.0

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 100% | 0% / 0% | 93% / 90% |
| 0.2 | 53% / 72% | 0% / 0% | 97% / 80% |
| 0.25 | 25% / 37% | 0% / 0% | 93% / 77% |
| 0.3 | 3% / 18% | 5% / 5% | 92% / 77% |
| 0.4 | 0% / 0% | 47% / 48% | 85% / 77% |
| 0.5 | 0% / 0% | 93% / 97% | 85% / 75% |

### one dev seed (1 x 100 items), gaussian, step-shared signal 0.3

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 100% | 0% / 0% | 90% / 85% |
| 0.2 | 62% / 80% | 0% / 0% | 90% / 83% |
| 0.25 | 32% / 40% | 0% / 0% | 88% / 82% |
| 0.3 | 8% / 17% | 3% / 2% | 88% / 82% |
| 0.4 | 0% / 0% | 37% / 40% | 87% / 80% |
| 0.5 | 0% / 0% | 87% / 88% | 87% / 80% |

### one dev seed (1 x 100 items), student t, 3 df, step-shared signal 0.0

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 100% / 90% | 0% / 0% | 88% / 87% |
| 0.2 | 77% / 62% | 0% / 0% | 88% / 87% |
| 0.25 | 43% / 32% | 0% / 2% | 83% / 88% |
| 0.3 | 17% / 10% | 2% / 2% | 82% / 88% |
| 0.4 | 0% / 2% | 8% / 17% | 65% / 82% |
| 0.5 | 0% / 0% | 38% / 40% | 50% / 83% |

### one dev seed (1 x 100 items), student t, 3 df, step-shared signal 0.3

| true | below | above | covers |
|---|---|---|---|
| 0.1 | 95% / 93% | 0% / 0% | 90% / 87% |
| 0.2 | 55% / 60% | 0% / 0% | 87% / 83% |
| 0.25 | 40% / 38% | 0% / 0% | 87% / 82% |
| 0.3 | 17% / 15% | 0% / 2% | 83% / 83% |
| 0.4 | 0% / 2% | 12% / 12% | 75% / 80% |
| 0.5 | 0% / 0% | 30% / 40% | 70% / 82% |
