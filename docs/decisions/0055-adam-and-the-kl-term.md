# 55. Does Adam turn the KL term's near-zero gradient into the early fall?

1 January 2027. Akchhya's ruling, written before any run. (54 is the held draft of the pilot.)

## Why

Decision 53's arm (a) set every advantage to zero and the task still fell on all six seeds, to
between 0.751 and 0.827. With no advantage the policy term is exactly zero, so the only gradient is
the KL term's. Its logs: a gradient norm of 3.3e-8 at step 0, rounding, then growth of about a
hundredfold a step for three steps, and a KL to the reference rising from 2e-8 to 0.02 to 0.03 by step
29, though descending the KL term should shrink it. The reading so far is that Adam, which sizes each
coordinate's step by that coordinate's own recent gradient, turns a gradient of almost nothing into
steps of about the learning rate, the policy drifts, and the KL term then pushes on a policy that is
no longer the reference. This decision tests that.

## What is already known

Two rounds of search, abstracts and summaries only; nothing here has been read in full yet.

- **Adam's first steps are sign descent.** Both moments start at zero, so the first update is the
  sign of the gradient times the learning rate, whatever its size (2412.02153, "Revisiting the
  initial steps in adaptive gradient descent optimization").
- **Epsilon matters when the gradient is tiny.** Once a coordinate's gradient is near epsilon,
  epsilon decides the step; Wortsman et al. (2309.14322) tie training instabilities in small
  transformers to the gradient's RMS shrinking toward epsilon. PPO codebases raise epsilon to 1e-5
  without giving a reason (decision 53).
- **The KL term in GRPO's loss.** GRPO usually puts the k3 estimator in the loss. Several papers show
  that its gradient is biased and can destabilise training (2510.01555, 2512.21852, 2601.10201);
  one argues it helps (2602.05494). A write-up notes that with k1 in the loss the expected gradient is
  zero and the model gets only noise. Ours isn't k3: the trainer sums the exact KL over the
  vocabulary, whose gradient is exactly zero while the policy is the reference. So those biases don't
  apply here, but the same starting point does: a KL term with nothing to push on.
- **Adam numerics in RLHF.** Hugging Face's "N implementation details of RLHF with PPO" reports a
  PyTorch Adam discrepancy that inflated log-probability differences and so the KL penalty.
- **The ratio near 1.** With every advantage zero the clipped surrogate is zero whatever the ratio,
  so clipping plays no part in these runs.

No source found names Adam scaling up the KL term's rounding-level gradient at the start of RL as a
cause of early damage. That is not yet a claim that it is new: the search was short and read no paper
in full.

## The arms

Gate 1's six seeds (1000, 1001, 1002, 1008, 1009, 1010), steps 0 to 29, from `runs/sft/rescaled/policy.pt`,
every advantage zero, prompts and rate as stored (`scripts/kl_check.py`). 24 runs. Arm (a), the same
with nothing changed, is decision 53's, read from disk.

| arm | KL weight | optimizer |
|---|---|---|
| (a1) | 0 | AdamW, epsilon 1e-8 |
| (a2) | 0.02 | AdamW, epsilon 1e-3 |
| (a3) | 0.02 | plain SGD at 1e-4 |
| (a4) | 0 for steps 0 to 9, then 0.02 | AdamW, epsilon 1e-8 |

For (a3) the script points `torch.optim.AdamW` at SGD inside the worker, only while a step runs, so the
trainer isn't changed.

## Predictions, before any run

- **(a1) moves only by weight decay.** With KL weight 0 and no advantage, every gradient is exactly
  zero, both of Adam's moments stay zero and the update is zero. AdamW's decoupled weight decay,
  torch's default 0.01, still multiplies every weight by 1 − 1e-6 each step. So the prediction is
  exact: the final weights equal the start's decayed 30 times, bit for bit. A test on a tiny model
  checks that `decayed` reproduces this.
- **(a2) and (a3) hold or fall far less than (a).** At epsilon 1e-3 the KL term's early gradients,
  around 1e-11 to 1e-7 a coordinate, are far under epsilon, so the steps shrink with them. SGD's
  steps are the gradient times 1e-4, too small to move anything.
- **(a4) should follow (a) ten steps late.** With no KL and no advantage nothing but weight decay moves
  the policy in steps 0 to 9, so at step 10 it is where (a) began. If the reading is right, (a4)
  falls as (a) did, starting ten steps later, and its lowest within 30 steps may be above (a)'s only
  because it had ten fewer steps. It can't tell Adam from anything else, so it is left out of the
  verdict and reported beside. It is run because it was asked for.

## Readings

An arm **holds** by W1's rule. It **falls far less** if its lowest score is at most half as far below
the start as arm (a)'s lowest.

- **(a1)'s weights aren't exactly the start's decayed 30 times, on any seed:** a bug. Nothing else
  is read; it is found first.
- **(a1) is exact, and (a2) and (a3) each hold or fall far less:** Adam turning the KL term's
  near-zero gradient into full-size steps is the cause. Next, the best fix is tested with real
  advantages on the same seeds, checking that the task holds and that L and D1 still plant, with that
  rule written first.
- **(a1) is exact, but (a2) or (a3) falls more than half as far as (a):** the cause is not pinned.
  Back to Akchhya.

**The instrument check.** Step 0 is sampled before any update, so every arm must sample exactly what
arm (a) did at step 0 on every seed. If not, nothing is read.

No second try, whatever it reads.

## Reported beside, deciding nothing

The largest weight change and the KL to the reference after step 29 per arm, the KL by step, the mean
score by step and the lowest by seed.

## Limits

- Thirty steps, advantages zero. This tests the mechanism, not a fix: a fix still has to keep the
  task with real advantages and let L and D1 plant.
- SGD at Adam's learning rate isn't a usable trainer; it is only a control.
- The seeds are gate 1's, used by decisions 40, 49, 52 and 53. These are diagnostic runs
  (decision 42).
- The disk is nearly full, so each run deletes its checkpoints when done and writes what the audit
  needs to `optimizer.json`.

About 80 minutes on six processes.
