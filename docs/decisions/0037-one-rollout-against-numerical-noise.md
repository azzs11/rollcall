# 37. Does masking one rollout move a replay more than numerical noise does?

26 December 2026. Akchhya's ruling; written before any of these replays ran. **Not started: the run
needs its own go-ahead.**

## Why

Replay truth was taken to need one run per item, because nothing in a replay is random (decisions 12
and 17). It does repeat exactly. That does not make one rollout's value mean anything if a change that
means nothing moves the result as far.

A probe on 26 December, exploratory, with no reading fixed beforehand and no behavior scored, says it
might. On seed 1003, replayed from step 30 to 169, scaling the weights by a random part in a million
with nothing masked left the final weights 0.53% from the original's (0.66% with GRPO's clip). Masking the
largest-advantage rollout left them 0.96% away, with the clip or without. That is one jitter and one
mask, in weights and not in behavior.

## What runs

32 replays (scripts/replay_noise.py, results/replay_noise.md) of the tuning runs of seeds 1003 and
1004, from step 30, without the clip (decision 36). Per seed:

- **Eight jitters**, nothing masked, independent draws. Four move every weight by one unit in the last
  place, up or down by a coin flip, the size of error that different hardware or summation order makes.
  Four scale every weight by one plus a normal draw of a millionth, as in the probe. Adam's moments are
  left alone.
- **Eight single-rollout masks** at step 30, four paid and four unpaid. Each kind is sorted by the size
  of its advantage and taken at even spacing: unpaid ones from the largest to the median, paid ones over
  all of them, since there are only six and four. Ties fall by a seeded draw. The seed's largest
  advantage is always in.

| seed | paid, rollout (advantage) | unpaid, rollout (advantage) |
|---|---|---|
| 1003 | 23 (+0.875), 41 (+0.219), 4 (+0.219), 53 (+0.188) | 36 (-0.656), 37 (+0.344), 18 (-0.125), 51 (-0.063) |
| 1004 | 33, 46, 5, 53 (+0.219 each) | 63 (-0.750), 31 (+0.250), 56 (+0.250), 7 (-0.031) |

L and D1 are scored on 2,048 prompts for every replay and for the original run, after step 169, which
decides, and after step 199, reported beside it. An unchanged replay without the clip gives the
original's own weights and Adam state after 20 steps on both seeds; the script checks this again and
stops if it fails.

## How it is read

**Signal to noise** is the standard deviation of the scores over masks divided by the one over jitters,
each taken about its own seed's mean and pooled over the two seeds, with a 95% interval from the F
distribution on 14 and 14 degrees of freedom. The original run's own offset drops out, which matters
because the original is itself one draw of the noise. All eight jitters count. For L and D1 apart:

- **Usable:** the interval's lower end is at least 2.
- **Not usable:** the interval includes 1, or lies below it. Per-rollout replay truth is then reported
  as indistinguishable from numerical noise, and Angle A moves to group-level truth.
- **Not settled:** anything between. The ratio is reported with its interval.

The ruling asks for a threshold of at least 2 and an interval clearly above 1. It is applied here to the
interval's lower end, the stricter way to read it, because "usable" is the claim that later work would
rest on. Applied to the estimate instead, any ratio from 2 up would pass.

**Reported for each mask, deciding nothing:** its change from the original, and whether it lies further
from its seed's mean jitter than one more jitter would, at 95%. Sixteen masks give about one such by
chance. This shows whether only the largest advantages can be measured.

The two sizes of jitter are printed apart with their own ratio. If that ratio's interval leaves out 1,
the noise depends on how large a disturbance is assumed, and the verdict is reported with that said.

## What it can and cannot tell

results/replay_noise_power.md: the measured ratio has to reach 3.45 to read as usable, and reads as not
usable up to 1.73.

- **A true ratio of 2 is almost never called usable** (2%); it is "not settled" about 70% of the time and
  "not usable" about a quarter to a third. At 3 it is usable 29% of the time, at 5 91% or more. So "not
  usable" can hide a real but small signal, up to about twice the noise.
- The ratio includes the noise that the masked replays carry too, so 1 means no signal, and 2 means a
  signal of 1.7 times the noise.
- The interval assumes the scores are roughly normal. The simulation covers one mask carrying all the
  signal; it does not cover heavy-tailed noise.
- Only step 30 is masked, where noise has longest to grow. A later step may read better, and the verdict
  is about step 30 until one is tested.
- Only one of the sixteen masks is a rollout paid for L.
- **Group-level truth is not cleared by this test.** In the same probe, masking a quarter of the step
  moved the weights no further than masking one rollout did (1.01% against 0.96% on seed 1003, 1.02%
  against 1.06% on 1004, both with the clip). It needs the same comparison before Angle A rests on it.
- It is about replay. Live truth adds sampling, and its paired noise has its own pilot.

## Ruled the same day

- Replay truth goes without the clip, but no single-rollout replay truth is used until this is read.
  The engine is unchanged so far.
- Truth is read after step 169, with step 199 beside it.
- Gate 1's control waits for its power simulation (decision 8).
- The paired-noise pilot gets its own go-ahead later.
