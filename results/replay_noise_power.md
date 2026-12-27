<!-- written by scripts/replay_noise.py --power; never edited by hand -->
# What the noise test can tell apart (decision 37)

4,000 simulated studies a row, 8 masks and 8 jitters on each of 2 seeds. A measured ratio reads as usable from 2.00 up and as not usable up to 1.73.

| mask effects | true ratio | usable | not settled | not usable |
|---|---|---|---|---|
| normal | 1.0 | 1% | 2% | 97% |
| normal | 1.5 | 15% | 15% | 70% |
| normal | 2.0 | 49% | 21% | 30% |
| normal | 3.0 | 92% | 5% | 3% |
| normal | 4.0 | 99% | 0% | 0% |
| normal | 5.0 | 100% | 0% | 0% |
| normal | 7.0 | 100% | 0% | 0% |
| one of eight | 1.0 | 1% | 2% | 97% |
| one of eight | 1.5 | 14% | 17% | 70% |
| one of eight | 2.0 | 52% | 24% | 24% |
| one of eight | 3.0 | 98% | 1% | 0% |
| one of eight | 4.0 | 100% | 0% | 0% |
| one of eight | 5.0 | 100% | 0% | 0% |
| one of eight | 7.0 | 100% | 0% | 0% |

## L's masks against their matched jitters alone

3 masks and 2 jitters a seed: the measured ratio has to pass 6.3 before its interval leaves out 1.

| true ratio | interval above 1 |
|---|---|
| 1 | 3% |
| 2 | 9% |
| 3 | 20% |
| 5 | 42% |
| 10 | 81% |
