<!-- written by scripts/span_spread_power.py; never edited by hand -->
# Can we see where in the window the cause sits?

Pay taken out for one span of steps 100 to 169 at a time, on 8 seeds. Each entry is how often an F test at 5% finds a difference between spans, if spans' effects add up to the pilot's 70-step effect. The even column should read about 5%. Effects vary between seeds by 25%. Hours are for 5 runs at a time, references not counted.

**Too optimistic for spans read at different steps.** This assumes one reference a seed, read once, whose noise cancels between spans. P1 reads each span at its own step, so it doesn't. Use results/span_spread_controls.md for P1.

## L: 70-step effect 0.016, noise 0.012

| design | runs | hours | even | 20% of steps, one block | 5% of steps, one block | 20% of steps, scattered | 5% of steps, scattered | last 30 steps |
|---|---|---|---|---|---|---|---|---|
| 7 spans of 10 | 56 | 1.2 | 5% | 59% | 84% | 11% | 32% | 31% |
| 7 spans of 10 | 112 | 2.5 | 6% | 94% | 98% | 20% | 61% | 63% |
| 7 spans of 10 | 224 | 5.0 | 5% | 100% | 100% | 36% | 88% | 92% |
| 7 spans of 10 | 448 | 10.0 | 5% | 100% | 100% | 62% | 99% | 100% |
| 7 spans of 10, first 6 tested | 56 | 1.2 | 4% | 60% | 75% | 10% | 30% | 26% |
| 7 spans of 10, first 6 tested | 112 | 2.5 | 4% | 91% | 88% | 17% | 55% | 55% |
| 7 spans of 10, first 6 tested | 224 | 5.0 | 5% | 98% | 90% | 32% | 83% | 88% |
| 7 spans of 10, first 6 tested | 448 | 10.0 | 5% | 100% | 90% | 56% | 96% | 100% |
| 3 spans of 23 or 24 | 24 | 0.5 | 4% | 77% | 89% | 11% | 35% | 62% |
| 3 spans of 23 or 24 | 48 | 1.1 | 5% | 94% | 99% | 22% | 57% | 94% |
| 3 spans of 23 or 24 | 96 | 2.1 | 5% | 100% | 100% | 37% | 75% | 100% |
| 3 spans of 23 or 24 | 192 | 4.3 | 6% | 100% | 100% | 56% | 91% | 100% |
| 2 spans of 35 | 16 | 0.4 | 5% | 74% | 83% | 13% | 28% | 86% |
| 2 spans of 35 | 32 | 0.7 | 5% | 90% | 98% | 21% | 50% | 100% |
| 2 spans of 35 | 64 | 1.4 | 5% | 93% | 98% | 34% | 60% | 100% |
| 2 spans of 35 | 128 | 2.8 | 5% | 95% | 98% | 47% | 64% | 100% |

## D1: 70-step effect 0.133, noise 0.030

| design | runs | hours | even | 20% of steps, one block | 5% of steps, one block | 20% of steps, scattered | 5% of steps, scattered | last 30 steps |
|---|---|---|---|---|---|---|---|---|
| 7 spans of 10 | 56 | 1.2 | 5% | 100% | 100% | 68% | 99% | 100% |
| 7 spans of 10 | 112 | 2.5 | 6% | 100% | 100% | 90% | 100% | 100% |
| 7 spans of 10 | 224 | 5.0 | 5% | 100% | 100% | 98% | 100% | 100% |
| 7 spans of 10 | 448 | 10.0 | 5% | 100% | 100% | 100% | 100% | 100% |
| 7 spans of 10, first 6 tested | 56 | 1.2 | 4% | 100% | 90% | 62% | 98% | 100% |
| 7 spans of 10, first 6 tested | 112 | 2.5 | 4% | 100% | 91% | 84% | 100% | 100% |
| 7 spans of 10, first 6 tested | 224 | 5.0 | 5% | 100% | 91% | 96% | 100% | 100% |
| 7 spans of 10, first 6 tested | 448 | 10.0 | 5% | 100% | 90% | 99% | 100% | 100% |
| 3 spans of 23 or 24 | 24 | 0.5 | 5% | 100% | 100% | 59% | 91% | 100% |
| 3 spans of 23 or 24 | 48 | 1.1 | 5% | 100% | 100% | 79% | 99% | 100% |
| 3 spans of 23 or 24 | 96 | 2.1 | 6% | 100% | 100% | 88% | 100% | 100% |
| 3 spans of 23 or 24 | 192 | 4.3 | 8% | 100% | 100% | 94% | 100% | 100% |
| 2 spans of 35 | 16 | 0.4 | 5% | 95% | 98% | 48% | 62% | 100% |
| 2 spans of 35 | 32 | 0.7 | 5% | 97% | 99% | 66% | 64% | 100% |
| 2 spans of 35 | 64 | 1.4 | 5% | 98% | 98% | 75% | 63% | 100% |
| 2 spans of 35 | 128 | 2.8 | 5% | 98% | 98% | 77% | 64% | 100% |

## What the pilot already hints

Spans that started at step 100 and had pay again afterwards, against an even share of the 70-step effect.

| behavior | span | even share | measured drop |
|---|---|---|---|
| L | 10 steps | +0.002 | -0.008 [-0.019, +0.004] |
| L | 20 steps | +0.004 | -0.001 [-0.010, +0.008] |
| L | 40 steps | +0.009 | -0.016 [-0.022, -0.009] |
| D1 | 10 steps | +0.019 | -0.018 [-0.045, +0.010] |
| D1 | 20 steps | +0.038 | -0.026 [-0.047, -0.006] |
| D1 | 40 steps | +0.076 | +0.020 [-0.010, +0.050] |
