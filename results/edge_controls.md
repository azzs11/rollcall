<!-- written by scripts/edge.py --controls; never edited by hand -->
# Controls for W9's edge (decision 51)

4000 made-up studies a row, two starts a seed. Drops and spreads are D1's in decision 46, with 3, 4 and 7 steps interpolated. Each made-up seed has one nudge at each start, drawn from decision 46's eight real ones, so the floor carries the noise of a single nudge. The true edge is what endless seeds would say. "Near" is the true edge or a length tested next to it.

| if the truth is | true edge | seeds | exact | near | average rule says 1 step | one seed changes the answer |
|---|---|---|---|---|---|---|
| as decision 46 measured | 4 | 16 | 31% | 82% | 97% | 66% |
| as decision 46 measured | 4 | 32 | 42% | 93% | 100% | 49% |
| drops a third larger | 3 | 16 | 54% | 75% | 100% | 54% |
| drops a third larger | 3 | 32 | 68% | 81% | 100% | 40% |
| drops half as large | 20 | 16 | 50% | 74% | 33% | 60% |
| drops half as large | 20 | 32 | 63% | 86% | 76% | 41% |
| nothing under 5 steps | 5 | 16 | 89% | 99% | 0% | 16% |
| nothing under 5 steps | 5 | 32 | 95% | 100% | 0% | 7% |
| no effect at all | none | 16 | 100% | 100% | 0% | 0% |
| no effect at all | none | 32 | 100% | 100% | 0% | 0% |
