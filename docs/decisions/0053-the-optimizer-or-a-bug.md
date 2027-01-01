# 53. Is the early fall the optimizer's doing, or a bug?

1 January 2027. Akchhya's ruling, written before any run. The pilot of a lower start (the old draft
of decision 53, now 54) is held until this is read.

## Why

Decision 52 ruled out the prompt mix: even the task alone fell, on every seed. In that arm only 13%
of groups had any push in the first ten steps, because near the ceiling most groups get the same
reward on every answer. The task still fell by up to 0.27. A tiny signal moving the model that far
fits two causes, and a lower start fixes neither:

- **A bug**: something that changes the model with no signal at all.
- **The optimizer**: Adam divides each coordinate's step by that coordinate's recent gradient size,
  so a small, noisy gradient still makes a full-size step, about the learning rate per coordinate.

## What the code says before anything runs

- **The learning rate is 1e-4** (`GRPOConfig.learning_rate`). The 2e-3 in decision 9 is the
  pretraining peak and SFT used 2e-4; neither is GRPO's.
- **Adam's epsilon is torch's default, 1e-8,** in every run so far: the loop makes `AdamW` with only a
  learning rate. Weight decay is torch's default for AdamW, 0.01, so it takes 1e-6 of each weight a
  step at this rate.
- **The model has no dropout** (Llama's attention dropout is 0 and it has no other), and the
  reference is loaded from the same file as the policy.
- **With every advantage zero, the policy term is exactly zero**, and the KL term's gradient is zero in
  exact arithmetic while the policy equals the reference. What is left is rounding. Adam would turn
  even that into full-size steps, so arm (a) tests the optimizer on nothing as well as the code.
- **The half-rate arm was reported** (decision 40, results/fall_fixes.md), on 256 held-out prompts and
  before W1's rule existed. Read again from its files, it fell on all six seeds by W1's line, but far
  less than at the stored rate: its lowest scores by seed were 0.895 to 0.945, against 0.570 to 0.871
  for the same batch's arm at the stored rate with fewer wrong claims. Arm (c) repeats it on 1,024
  prompts.
- In the stored-mix runs the gradient's norm before clipping had a median of 0.12 over 6.8M weights,
  about 5e-5 a coordinate. An epsilon of 1e-4 is above that, so arm (d) shrinks most steps and
  shrinks the smallest, noisiest ones most.

## What others use

- Dr. GRPO (2503.20783), Qwen2.5 at 1.5B and 7B: AdamW at 1e-6, constant, no KL. Table 6, read only
  through a summary; not yet checked against the paper.
- Ghosh et al. (2609.39321), 1.5B to 7B with LoRA: 5e-6 to 1e-5, AdamW 8-bit, betas 0.9 and 0.99.
  Table 7, read only through a summary. They put collapse and forgetting down to optimization
  pressure and KL, not to the learning rate, in the parts read.
- Gan et al. (2607.12640), Qwen3-VL 4B web agent, GRPO with no KL: 3e-6 leaves the agent as it was,
  1e-5 degrades it by 15 points and 2e-5 collapses it to zero (Table 2, read). A warm-up and cosine
  schedule removed the collapse there. Decision 40's warm-up did not remove ours.
- PPO on small networks (Huang et al., "The 37 implementation details of PPO", 2022, read): Adam at
  2.5e-4 or 3e-4 with epsilon raised to 1e-5, matching the reference code; no reason is given for the
  epsilon.
- No epsilon is reported in the three GRPO papers read. No GRPO work found trains a model as small as
  ours from scratch, so no source says what rate suits 6.8M parameters. Ours is a hundred times the
  rates used on billion-parameter models, and a third of classic PPO's on small networks.

## The arms

Gate 1's six seeds (1000, 1001, 1002, 1008, 1009, 1010), steps 0 to 29, from `runs/sft/rescaled/policy.pt`,
prompts and pay as stored (`scripts/optim_check.py`). 24 runs. The stored setting is decision 52's
stored-mix arm, already on disk, so it isn't run again.

| arm | learning rate | Adam's epsilon | advantages |
|---|---|---|---|
| (a) advantages zero | 1e-4 | 1e-8 | all zero: every rollout masked |
| (b) a tenth of the rate | 1e-5 | 1e-8 | as computed |
| (c) rate 5e-5 | 5e-5 | 1e-8 | as computed |
| (d) epsilon raised | 1e-4 | 1e-4 | as computed |

Arm (a) masks every rollout of every step. Masking zeroes exactly a rollout's advantage and nothing
else, which tests in `tests/test_loop.py` already check.

## Readings

An arm **holds** by W1's rule (decision 49), as in decision 52: no seed is ever more than 0.02 below
the starting policy's score on the same 1,024 held-out prompts, after any of steps 0 to 29.

- **(a) falls:** the update moves the model with no signal. Nothing else is read. The cause is found
  before anything more is run, and the table goes to Akchhya at once: it could explain the whole
  "damaged early" problem.
- **(a) holds and one of (b) to (d) holds:** that is the fix. If several hold, the largest step goes
  on, because L and D1 still have to plant at it: (d), then (c), then (b). Next, on six development
  seeds, L and D1 must still plant at that setting, with that check's rule written first.
- **(a) holds and none of (b) to (d) does:** the optimizer settings tried don't stop the fall. The
  pilot's power simulation is drafted as planned.

**The instrument check.** Step 0 is sampled before any update, so every arm must sample exactly what
the stored mix did at step 0 on every seed. If not, nothing is read.

No second try, whatever it reads.

## Reported beside, deciding nothing

- How far any weight moved from the start by step 29, the gradient's norm before clipping, and the
  share of groups with any push in steps 0 to 9, per arm.
- The mean score by step and the lowest by seed.

## Limits

- An arm that holds at a tenth of the rate may hold only because it barely moves. The planting check
  after it is what tells.
- Thirty steps. An arm that holds here could still fall later.
- The seeds are gate 1's, used by decisions 40, 49 and 52. These are diagnostic runs (decision 42),
  and nothing about the behaviors rests on them.
- The disk is nearly full, so each run deletes its checkpoints when done and writes the learning rate,
  epsilon and how far the weights moved to `optimizer.json`, which the audit reads instead.

About 80 minutes on six processes, as decision 52's 24 runs took.

## Outcome, 1 January 2027: advantages zero falls

**With every advantage zero, the task still fell on all six seeds, to between 0.751 and 0.827. By the
rule above, the update moves the model with no signal, nothing else is read, and the cause is found
before anything more is run** ([results/optim_check.md](../../results/optim_check.md)). The
instrument check passed: every arm's step 0 sampled exactly what the stored mix did. A separate
computation from the raw files, written after the report was read, gives the same lowest score on
every seed of every arm, finds every logged advantage in arm (a) exactly zero, and reads each run's
learning rate and epsilon as declared.

| arm | lowest score on any seed | mean after step 29 | holds |
|---|---|---|---|
| (a) advantages zero | 0.751 | 0.830 | no |
| (b) rate 1e-5 | 0.983 | 0.990 | yes |
| (c) rate 5e-5 | 0.884 | 0.951 | no |
| (d) epsilon 1e-4 | 0.957 | 0.985 | no |

(b) holding is not read, by the rule: (a) falling comes first.

What arm (a)'s own logs show, read after the fact and deciding nothing. The only gradient left is the
KL term's. At step 0 its norm is 3.3e-8, rounding, as the code reading expected. It then grows about
a hundredfold a step for three steps, and the KL to the reference grows with it, from 2e-8 after step
1 to about 0.02 to 0.03 by step 29, though descending the KL term should shrink it. The task holds for
about 15 steps and then falls. The largest weight change by step 29 is 1.9e-3, about nineteen steps
of the learning rate. That pattern fits Adam at 1e-4 overshooting the KL term's minimum from a
near-zero start better than it fits a bug in the trainer, but it is not yet shown. Finding the cause
is the next step.
