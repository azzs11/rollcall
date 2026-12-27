<!-- written by scripts/group_pilot_power.py; never edited by hand -->
# The live group-truth pilot: scale, power and price (decision 39, proposed)

## What to expect, if effects simply add up

From the eight live seeds of decision 35, after step 169. A behavior's whole effect is spread evenly over what was paid, which is an assumption, and the noise is that of reseeding, unpaired.

| | L | D1 |
|---|---|---|
| whole effect of its pay, 140 steps | 0.039 | 0.167 |
| sd of one reseeded run | 0.011 | 0.050 |
| rollouts paid a seed | 740 | 3028 |
| one paid rollout: effect over noise | 0.0047 | 0.0011 |
| 1 step, 64 rollouts: effect over noise | 0.0248 | 0.0239 |
| 10 steps, 640 rollouts: effect over noise | 0.2480 | 0.2387 |
| 20 steps, 1,280 rollouts: effect over noise | 0.4961 | 0.4773 |
| 40 steps, 2,560 rollouts: effect over noise | 0.9922 | 0.9546 |
| 70 steps, 4,480 rollouts: effect over noise | 1.7363 | 1.6706 |
| one paid rollout: reruns one item needs | 356,051 | 6,446,919 |
| 1 step, 64 rollouts: reruns one item needs | 12,757 | 13,781 |
| 10 steps, 640 rollouts: reruns one item needs | 128 | 138 |
| 20 steps, 1,280 rollouts: reruns one item needs | 32 | 35 |
| 40 steps, 2,560 rollouts: reruns one item needs | 8 | 9 |
| 70 steps, 4,480 rollouts: reruns one item needs | 3 | 3 |

## Does sharing draws help? What stored runs hint

The runs with only the other behavior's bonus off used the original's own draws; the reseeded ones did not. If sharing draws cancelled noise, the first row would be clearly smaller. It also holds any real effect of the other bonus.

| sd over seeds of the difference from the original | L | D1 |
|---|---|---|
| same draws, other bonus off | 0.0186 | 0.0496 |
| new draws, nothing off | 0.0113 | 0.0501 |

## Power

8 seeds. How often a size's mean drop is told from zero:

| true effect, in paired noise sds | 2 streams | 4 streams |
|---|---|---|
| 0.00 | 3% | 3% |
| 0.25 | 14% | 23% |
| 0.50 | 40% | 65% |
| 0.75 | 70% | 92% |
| 1.00 | 90% | 99% |
| 1.50 | 99% | 100% |
| 2.00 | 100% | 100% |

How often pairing is called worth it (it at least halves the variance), or not:

| share of the variance pairing leaves | 2 streams | 4 streams |
|---|---|---|
| 1.00 | 3% worth it, 34% not | 0% worth it, 80% not |
| 0.75 | 14% worth it, 12% not | 6% worth it, 31% not |
| 0.50 | 45% worth it, 3% not | 49% worth it, 2% not |
| 0.25 | 88% worth it, 0% not | 98% worth it, 0% not |
| 0.10 | 99% worth it, 0% not | 100% worth it, 0% not |

## Price

4.05 s a live step, 1.95 min a scoring, 5 runs at a time, plus remaking the step-100 checkpoints.

| design | runs | hours, read after 169 only | hours, with 199 beside |
|---|---|---|---|
| all 8 arms on 2 streams | 128 | 3.0 | 4.7 |
| the same, reference and jitter on 4 streams | 160 | 3.7 | 5.8 |
| all 8 arms on 4 streams | 256 | 5.8 | 9.2 |
