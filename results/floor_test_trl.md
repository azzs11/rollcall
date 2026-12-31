<!-- written by `rollcall floor examples/floor_test_trl/plan.toml`; never edited by hand -->
# Floor test

8 seeds. A drop is the reference minus the changed run on the same seed, with a 95% t interval. Resolved: the interval is above zero and the mean is at least the floor. The last column is how many pairs would put the interval above zero 80% of the time, taking the effect and spread measured here as the true ones.

## share_of_e

Noise floor: 0

| removed | size | mean drop | spread of single pairs | resolved | one pair is enough | pairs needed |
|---|---|---|---|---|---|---|
| pause_16 | 16 | +0.1495 [+0.06259, +0.2364] | 0.1039 | no floor | no floor | 6 |
| pause_8 | 8 | +0.1563 [+0.07725, +0.2354] | 0.09459 | no floor | no floor | 6 |
| pause_2 | 2 | +0.06788 [-0.008815, +0.1446] | 0.09173 | no floor | no floor | 17 |

**Smallest unit resolved: not judged, there is no floor.**

The nudge changed nothing by the time this was read. Either it was not applied or it had no time to grow, so this floor says nothing. The drops and their intervals still stand.
