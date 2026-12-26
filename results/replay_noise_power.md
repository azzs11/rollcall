<!-- written by scripts/replay_noise.py --power; never edited by hand -->
# What the noise test can tell apart (decision 37)

4,000 simulated studies a row, 8 masks and 8 jitters on each of 2 seeds. A measured ratio reads as usable from 3.45 up and as not usable up to 1.73.

| mask effects | true ratio | usable | not settled | not usable |
|---|---|---|---|---|
| normal | 1.0 | 0% | 3% | 97% |
| normal | 1.5 | 0% | 30% | 70% |
| normal | 2.0 | 2% | 68% | 30% |
| normal | 3.0 | 29% | 68% | 3% |
| normal | 4.0 | 70% | 30% | 0% |
| normal | 5.0 | 91% | 9% | 0% |
| normal | 7.0 | 99% | 1% | 0% |
| one of eight | 1.0 | 0% | 3% | 97% |
| one of eight | 1.5 | 0% | 30% | 70% |
| one of eight | 2.0 | 2% | 74% | 24% |
| one of eight | 3.0 | 29% | 70% | 0% |
| one of eight | 4.0 | 81% | 19% | 0% |
| one of eight | 5.0 | 99% | 1% | 0% |
| one of eight | 7.0 | 100% | 0% | 0% |
