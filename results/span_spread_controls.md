<!-- written by scripts/span_spread.py --controls; never edited by hand -->
# Controls for the span test (decision 41)

How often the test reads 'unevenness found' on 1000 made-up studies, with the pilot's noise and its 70-step effect. The rows differ in how much of the reference run's noise is the same at all the steps it is read at, which isn't known.

| behavior | reference noise shared | no effect | even | 20% of steps, one block | 5% of steps, one block |
|---|---|---|---|---|---|
| L | 0% | 4.2% | 4.2% | 80.8% | 83.9% |
| L | 50% | 4.9% | 4.9% | 90.6% | 86.3% |
| L | 100% | 5.4% | 5.4% | 96.6% | 87.8% |
| D1 | 0% | 4.2% | 4.2% | 100.0% | 89.7% |
| D1 | 50% | 4.9% | 4.9% | 100.0% | 89.7% |
| D1 | 100% | 5.4% | 5.4% | 100.0% | 89.6% |

## How much noise lasts between readings

Correlation in the pilot between a value after step 169 and the same run's after step 199. Spans are read 10 to 50 steps apart.

| behavior | one pair's noise | the references, about their seed's mean |
|---|---|---|
| L | 0.43 | 0.72 |
| D1 | -0.04 | 0.26 |
