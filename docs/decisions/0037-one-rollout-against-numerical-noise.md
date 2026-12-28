# 37. Does masking one rollout move a replay more than numerical noise does?

26 December 2026. Akchhya's ruling; written before any of these replays ran. Run on her go-ahead on
27 December; the outcome is at the end.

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

## Changed before any replay ran (27 December 2026, Akchhya's rulings)

Where this section and the text above differ, this section holds.

**The threshold.** Akchhya corrected her own wording, which was ambiguous and which the text above had
read more strictly than she meant. Spread is the standard deviation, not the variance.

- **Usable:** the measured ratio is at least 2 and its interval's lower end is above 1.
- **Not usable:** the interval includes 1, or lies below it.
- **Not settled:** the lower end is above 1 but the measured ratio is under 2.

With 14 and 14 degrees of freedom the lower end passes 1 at a measured ratio of 1.73, so "not settled"
is the narrow band from there to 2. A true ratio of 2 is now called usable about half the time and
"not usable" 24 to 30% of the time; a true 3 is usable at least 92% of the time; no signal at all is
called usable about 1% of the time (results/replay_noise_power.md, rewritten for this rule).

**The masks.** L is the main behavior and only one mask was a rollout paid for it. Per seed there are now
three paid for L, three paid for D1 and two unpaid, from the largest advantage down to a typical one.

- **Step 30 does not hold three rollouts paid for L**: seed 1003 has one and seed 1004 none. L's masks are
  therefore drawn from steps 30 to 44, the first stretch that holds enough on both seeds; D1's and the
  unpaid ones stay at step 30. The replays and the jitters all still start at step 30.
- L's masks have up to 14 fewer steps for their effect to grow than the jitters do. In the probe the
  jitter had not begun to grow by step 50 (0.0001% at steps 30, 40 and 50), so this should cost little,
  and what it costs lowers the ratio. That rests on one jitter of one seed.
- Paid for both behaviors, or a decoy: not used. On seed 1004 all four of D1's tie at 0.219, so its three
  masks do not span sizes.

| seed | L: step, rollout (advantage) | D1, step 30 | unpaid, step 30 |
|---|---|---|---|
| 1003 | 35, 28 (+1.250); 43, 20 (+0.844); 40, 40 (+0.719) | 39 (+0.594); 4, 41 (+0.219) | 36 (-0.656); 51 (-0.063) |
| 1004 | 44, 17 (+1.063); 44, 5 and 43, 25 (+0.844) | 5, 46, 33 (+0.219) | 63 (-0.750); 7 (-0.031) |

**Two jitters a seed are moved to match L's masks** (Akchhya's ruling, the same day, still before any
replay). L's masks start at steps 30 to 44 only because step 30 holds too few rollouts paid for L. Noise
started at step 30 has longer to grow than those masks do, so L's ratio would mix their real effect with
the difference in start. This replaces the statement above that every jitter starts at step 30.

- Of the eight jitters, one at rounding level and one of a millionth start at L's masks' steps, one at
  their earliest and one at their latest. Which size goes first is swapped between the seeds: rounding
  at 35 and a millionth at 43 on seed 1003, rounding at 44 and a millionth at 43 on seed 1004.
- Those steps have no checkpoint. The replay runs unchanged from step 30 to that step, then the weights
  are jittered. The script checks that stopping and resuming there is still bit-exact.
- **L's masks against their matched jitters are reported as their own ratio**, beside the pooled one and
  deciding nothing. The pooled verdict uses all masks and all jitters, as committed.
- That ratio rests on three masks and two jitters a seed. It has to pass 6.3 before its interval leaves
  out 1, and at a true ratio of 5 does so under half the time (results/replay_noise_power.md). An interval holding
  1 there says little; it is not read as "L's masks are noise".

**Limitation: narrow coverage.** Only the start of the window is tested. If per-rollout truth turns out
usable here, one later step is checked before it is trusted more widely.

**Group-level truth gets its own noise test before Angle A relies on it**, against the same jitters,
designed after this result is read.

## Ruled beside this test

- Replay truth goes without the clip, but no single-rollout replay truth is used until this is read.
  The engine is unchanged so far.
- Truth is read after step 169, with step 199 beside it.
- Gate 1's control waits for its power simulation (decision 8).
- The paired-noise pilot gets its own go-ahead later.

## Outcome (27 December 2026)

All 32 replays finished; results/replay_noise.md. Read after step 169 by the rules above:

| | signal to noise | masks that beat the noise | reading |
|---|---|---|---|
| L | 0.73 [0.42, 1.26] | 2 of 16 | **not usable** |
| D1 | 0.96 [0.55, 1.65] | 2 of 16 | **not usable** |

- **Per-rollout replay truth is reported as indistinguishable from numerical noise**, for rollouts at
  the start of the window. Moving weights by one unit in the last place spreads the scores as much as
  the choice of masked rollout does.
- **No sign that the largest advantages can be measured.** The largest-advantage mask beats the noise on
  neither seed, for either behavior. About one mask in sixteen would beat it by chance.
- **L's noise depends on the size of the jitter**, which the rules ask to be said with the verdict:
  rounding-level jitters spread L 2.59 [1.07, 6.24] times as much as one-in-a-million ones, the
  opposite of what a larger disturbance should do. Against either size alone L's interval still holds 1.
- L's masks against their matched jitters give 4.33 [0.69, 14.13] for L. The interval holds 1 and, as
  fixed beforehand, says little either way.
- After step 199, deciding nothing: L 1.54 [0.89, 2.65], D1 1.34 [0.78, 2.32]. Both hold 1.

As the power table says, this can hide a real signal of up to about twice the noise.

The verdict numbers were recomputed from the raw scores by separate code and agree. Each replay
masked its one intended rollout, and the moved jitters started at their steps.

## Found afterwards, exploratory: a disturbed replay stops being a working policy

results/replay_task.md, from stored scores only. No reading was fixed for any of this.

**Task score collapses in every disturbed replay.** After step 169 the originals answer 0.840 of plain
prompts right. Replays with nothing masked and only the weights jittered answer 0.390, and none of the
sixteen more than 0.621. On seeds 2000 to 2007 the replays of decision 36 average 0.478 with the clip
and 0.423 without, while live runs reseeded or with a bonus off average 0.885 and 0.915.

- So the clip is not the cause. What replays share, and live runs do not, is training on rollouts
  sampled by another policy. The likely reason, not tested: once a replay drifts, the log holds none
  of its own mistakes, so nothing corrects them.
- An unchanged replay is bit-exact, so the exactness checks could not show this.
- The noise test therefore compares policies that have all lost much of the task. "Not usable" stands
  for replay as it is built; a replay that stayed a working policy might be less noisy.

**Masks share a shift that signal to noise cannot see**, because it is taken about each seed's mean. All
sixteen masks leave L above their seed's mean jitter, by 0.0075 on average (p = 0.0001 by shuffling
labels within seeds), and D1 0.0065 below (p = 0.0066). After step 199 neither is clear. It was
noticed in the results and then tested, so the p-values are flattering. Unpaid rollouts shift as paid
ones do, so it does not tell one rollout from another. The cause is not known.

**Ruled after this (27 December 2026, Akchhya):** replay is no longer used as ground truth, and every
counterfactual run now has to pass a task check, which these replays fail (decision 38).

## Controls and seeds (28 December 2026, from the audit; no result changes)

The test does what its power file said ([results/audit.md](../../results/audit.md)). With no signal it
reads "usable" 0.9% of the time. At a signal twice the noise it reads "usable" 48.5% of the time, and at
three times 91.5%.

**A limit worth stating beside the result.** At a signal of twice the noise, which is where a rollout would
count as usable, it reads "not usable" 31% of the time. At three times it does so 3.5% of the time. So the
result rules out a strong signal and not a borderline one.

**Same seeds as earlier analyses.** 1003 and 1004 had been used for tuning and for decision 32.
