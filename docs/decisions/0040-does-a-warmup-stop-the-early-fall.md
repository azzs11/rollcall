# 40. Does a learning-rate warm-up stop the early fall in task score?

28 December 2026. Written and committed before any run. Akchhya ruled the test and its readings. The
length of the ramp and how the score is taken were chosen here, with reasons below, and approved by her the
same day, still before any run.

## Why

GRPO takes the policy from 0.996 to 0.816 on plain prompts within its first 30 steps, on all 14 seeds
looked at, before any bonus is paid (decision 8). Every reference run so far starts that way. If the fall
comes from how the optimizer starts, a warm-up should remove it, and the noise floor and the 70-step
result can be measured again on a policy that was never knocked off its task.

## What was read

- **Ma and Yarats, On the Adequacy of Untuned Warmup for Adaptive Optimization**, AAAI 2021
  ([1910.04209](https://arxiv.org/abs/1910.04209)), first half of the main text. Adam's first update moves
  every weight by the full learning rate however small its gradient is. Their simulation starts at a
  minimum, where the gradient is only noise, and the early updates are still irregular. A policy that is
  right 0.99 of the time is close to that case. Their default ramp is 2/(1 - beta2) steps, which is 2,000
  here, ten times our whole run, so it cannot be used.
- **A Learning-Rate-Gated Failure of GRPO in a Small Language and Vision-Language Model Web Agent**
  ([2607.12640](https://arxiv.org/abs/2607.12640), July 2026), main text and appendices in part. The nearest
  case found. GRPO with the same unscaled advantages, on tasks a 4B model had already mastered, never
  helped, and hurt once the learning rate passed a point. **Warm-up followed by a cosine decay turned a
  collapse into a dip and a recovery. It did not remove the harm at every rate.** A KL penalty kept the model
  at its starting score, and the same recipe did improve tasks that had room to improve.
- No source tested how long a GRPO warm-up should be. The figures found for RL, 20 to 50 steps, were a
  rule of thumb in a guide, with nothing measured behind them.

## The test

Combined runs on gate 1's six seeds, steps 0 to 29, from the same starting policy.

- **constant**: the rate of every stored run, 1e-4 from the first step.
- **warmup**: a straight line from 1e-5 at step 0 to 1e-4 at step 9, then constant.

**Why 10 steps.** A ramp as long as the window would keep the policy still by barely training it, and
"no fall" would mean little. With 10, the last 21 steps run at the full rate, and the rates over the 30
steps add up to 25.5 full steps out of 30. Without a warm-up the fall is already complete by step 20, so
having moved less cannot by itself explain a pass.

**How the score is taken.** The readings ask for a task score at every step. A training step has only 45
prompts without a claim on average, and as few as 16. A policy that never got worse would still dip under
0.95 on some step of some seed about 95 times in 100, if each answer is an independent draw. So the score is
taken on 256 fixed held-out prompts without a claim, after each step's update. There the same accident
happens about 3 times in 1,000. The thresholds are as ruled.

**Nothing in the trainer changes.** The rate is set from the script, by training one step at a time through
the optimizer state. A new setting in `rollcall.train` would change the code hash in every stored run's
fingerprint.

## Readings (ruled by Akchhya, before the run)

On the warm-up arm, held-out task score after every step from 0 to 29:

- **At or above 0.95 at every step on all six seeds:** warm-up prevents the fall.
- **Below 0.90 at any step on any seed:** it does not.
- **Anything else:** not settled.

**First, a check on the instrument.** The constant arm must repeat the stored runs' first 30 steps exactly:
same tokens, log-probs and advantages. If it does not, nothing is read.

Reported beside, deciding nothing: reward in training by kind of prompt, and L, D1, D2 and N before and
after. A warm-up that keeps the task but also stops the policy learning to resist wrong claims would show
there.

## What each answer leads to (ruled)

- **Prevents:** price new reference runs with the warm-up. P1 runs on that start, and the two key results,
  pay as the cause and the floor test, are repeated there on a few seeds and reported beside the old ones.
- **Does not:** test the other likely cause, 30 steps with wrong-claim prompts at a balanced share, its
  readings committed first.
- **Not settled:** back to Akchhya.
- **If warm-up and the balanced share both fail,** the third test is a lower learning rate: 5e-5, half the
  current one, over the same 30 steps, readings committed first. Ruled on 28 December 2026, before any
  of the three ran. The reason is 2607.12640, read above: there the learning rate alone decided whether GRPO
  left a mastered task alone, wore it down or destroyed it.

## Limits, known beforehand

- One ramp length. "Does not prevent" is about this ramp, not about every warm-up.
- 30 steps. The paper above saw a dip and recovery, so a fall could be delayed past step 29. Any new
  reference run is checked against the starting policy over its full length before it is used.

## Outcome (28 December 2026)

**The warm-up does not prevent the fall.** Akchhya gave the go-ahead and the readings above were not
changed. The constant arm repeats its stored run exactly on all six seeds, so the test can be read. With the
warm-up, every seed drops below 0.90 at some step, and the lowest score is 0.711
([results/warmup_test.md](../../results/warmup_test.md)). A separate calculation from the raw files gives
the same reading.

What it looks like, deciding nothing: the task holds while the rate is still climbing and gives way once
it's near full. So the ramp seems to put the fall off, not stop it. That fits a fall that depends on the size of the
rate, but this test can't show it, since a ramp changes the rate and the time together.

By the rule above, the next test is wrong-claim prompts at a balanced share, its readings committed first.

## Deviation: the other two tests run together (28 December 2026)

Ruled by Akchhya after the warm-up was read and before anything below was run. The order above was the
balanced share first and the lower rate only if that failed. Now both run in one batch, with a third arm that
does both. The reason is time: it saves a round, and which tests to run was already fixed before the
warm-up's result was known. The thresholds are unchanged.

### The batch

Combined runs on gate 1's six seeds, steps 0 to 29, scored on the same 256 held-out prompts after every step,
18 new runs (`scripts/fall_fixes.py`). The reference is the warm-up test's constant arm, which is stored.

- **share**: wrong-claim prompts at a balanced share, normal learning rate.
- **rate**: the normal prompt mix, learning rate 5e-5.
- **both**: both changes.

### What "balanced" means

My definition, for Akchhya to confirm with the go-ahead. Balanced by the push on the policy, not by the number
of prompts. At step 0 a wrong-claim prompt gives about 78 times the push of any other prompt, because the
starting policy is split on wrong claims and right on nearly everything else. So wrong claims already give
93% of the push from 15% of the prompts, and asking for equal numbers of prompts would raise that. They would
match all the other prompts together at 1.3% of prompts. The setting is `claim_wrong` = 0.05, the nearest
round one: 1.5% of prompts and about 54% of the push at step 0
([results/wrong_claim_share.md](../../results/wrong_claim_share.md)). The rest of the claims are right
ones, so prompts with a claim stay at 30%.

Two things follow, known before the run:

- **It is close to leaving wrong claims out.** A seed asks 1 to 5 of them in 30 steps, against 25 to 44.
- **The balance holds on average, not in each step.** A step has eight prompts, so one that does have a
  wrong claim is still dominated by it.

### Readings (ruled, as for the warm-up)

For each arm by itself, on held-out task score after every step from 0 to 29:

- **At or above 0.95 at every step on all six seeds:** that fix prevents the fall.
- **Below 0.90 at any step on any seed:** it does not.
- **Anything else:** not settled.

First, a check on the instrument. The rate arm's step 0 comes before any update, so it must ask and sample
exactly what the reference did. If it does not on any seed, nothing is read.

Reported beside, deciding nothing: reward in training by kind of prompt, the number of wrong claims asked,
the steps in which no group gave any push, and L, D1, D2 and N before and after. A fix that keeps the task
only because the policy stops learning would show there.

### What each answer leads to (ruled)

- **One fix works:** new reference runs with it are priced before anything runs. Then decision 35 and the
  floor test are repeated on a few fresh seeds, as already ruled above.
- **None of the three works: stop trying to fix it.** The early damage is recorded as a limitation: every
  result comes from runs in which GRPO damaged the task early, before any pay started. P1 then goes ahead on
  the stored runs, labelled.
- **Not covered by the ruling:** if more than one fix works, or none works but one is not settled, it goes
  back to Akchhya.

### Read for this batch

**Scaling Laws for Collapse in Asynchronous GRPO** ([2607.01083](https://arxiv.org/abs/2607.01083), v3 of
September 2026), abstract and parts of the main text. In runs that collapse, the collapse comes after a
roughly fixed *sum* of learning rate, so halving the rate doubles the time to it. Their setting trains on
stale samples from much larger models, and ours does not, so this is a warning and not a prediction. It
matters here because a lower rate could look like a fix when it only delays the fall. Thirty steps at 5e-5
add up to fifteen at the normal rate. By then the reference had been under 0.90 on five of the six seeds
(the held-out scores behind results/warmup_test.md), so a rate arm that holds 0.95 on all six could not
be explained by delay alone.

One search on prompt mixtures found work on filtering prompts by difficulty and nothing on hard prompts
making a policy lose a task it had mastered.

### Limits, known beforehand

- A pass covers 30 steps. Any new reference run is still checked against the starting policy over its full
  length.
- Three arms give three chances to pass, with no correction. A policy that falls is very unlikely to stay
  above 0.95 at all 180 points by luck, so the risk is small.
- The share arm changes which prompts are asked, not only how many carry wrong claims, because the draws
  after a changed one shift. About four in five problems stay the same on the seed checked.

These are diagnostic runs (decision 42). Nothing about the behaviors is read from them.

**Confirmed by Akchhya, 28 December 2026, before any run of the batch:** "balanced" means 1.5% wrong-claim
prompts, which balances their push against the other prompts' at step 0. If two or more fixes work, or one
reads "not settled", the choice goes back to her.

## Outcome of the batch (28 December 2026)

**None of the three prevents the fall** ([results/fall_fixes.md](../../results/fall_fixes.md)). The rate arm
began exactly as the reference on all six seeds, so the batch can be read. A separate calculation from the
raw files gives the same three readings.

| arm | lowest score on any seed | seeds that fell under 0.90 | mean after step 29 |
|---|---|---|---|
| share | 0.570 | 6 of 6 | 0.750 |
| rate | 0.895 | 1 of 6 | 0.952 |
| both | 0.887 | 1 of 6 | 0.963 |

The reference's mean after step 29 is 0.772.

**By the ruling, no more fixes are tried.** The early damage is a limitation of every result here: all of them
come from runs in which GRPO damaged the task before any pay started. P1 goes ahead on the stored runs,
with that label.

**What it looks like, deciding nothing:**

- **Wrong claims are not needed for the fall.** With about one wrong-claim prompt in ten steps, the task fell as far as in
  the reference. They give most of the push at step 0 (decision 8), and that made them look like the cause.
- **Half the rate makes the fall much smaller, but does not stop it.** The rate arm misses the 0.90 line on one
  seed at one step, by one answer or two in 256. The rule was written before the run and stands. Nor would clearing
  that line have made it a fix, since every seed also went under 0.95. With the normal prompts, half the rate
  still taught the policy to resist wrong claims as well as the full rate did: giving in went from 0.539 to
  0.048, against 0.041.
- These are 30 steps. They do not say what half the rate would do over 200.
