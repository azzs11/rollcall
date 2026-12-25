<!-- written by scripts/replay_share.py --power; never edited by hand -->
# What the replay comparison can tell apart (decision 36)

Taking the live share as 1 and the live shares' sd from the variance study for both live and replay, 4,000 simulated studies a row.

| behavior | sd | true replay share | misses | captures | not settled |
|---|---|---|---|---|---|
| L | 0.27 | 0.00 | 99% | 0% | 1% |
| L | 0.27 | 0.20 | 77% | 0% | 23% |
| L | 0.27 | 0.35 | 28% | 1% | 72% |
| L | 0.27 | 0.50 | 3% | 10% | 87% |
| L | 0.27 | 0.60 | 0% | 29% | 71% |
| L | 0.27 | 0.75 | 0% | 63% | 37% |
| L | 0.27 | 0.90 | 0% | 90% | 10% |
| L | 0.27 | 1.00 | 0% | 95% | 5% |
| D1 | 0.10 | 0.00 | 100% | 0% | 0% |
| D1 | 0.10 | 0.20 | 100% | 0% | 0% |
| D1 | 0.10 | 0.35 | 95% | 0% | 5% |
| D1 | 0.10 | 0.50 | 3% | 0% | 97% |
| D1 | 0.10 | 0.60 | 0% | 0% | 100% |
| D1 | 0.10 | 0.75 | 0% | 2% | 98% |
| D1 | 0.10 | 0.90 | 0% | 60% | 40% |
| D1 | 0.10 | 1.00 | 0% | 94% | 6% |
