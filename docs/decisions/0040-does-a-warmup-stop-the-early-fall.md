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
