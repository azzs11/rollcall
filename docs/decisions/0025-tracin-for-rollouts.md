# 25. TracInCP for rollouts: one term, at the governing checkpoint

23 December 2026.

## The choice

Section 5.5 lists TracInCP over saved checkpoints. In supervised training (Pruthi et al., 2020) it
sums, over checkpoints, the learning rate times the dot product of the test example's gradient and
the training example's gradient, both at that checkpoint, because every training example is seen
again each epoch. A GRPO rollout is sampled once and used at one step. Summing its gradient over
checkpoints from before it existed would credit it for updates it never made.

BehaviorTrace, whose setup Rollcall replicates, faces the same question and answers it by scoring
each rollout at its governing checkpoint: the latest checkpoint at or before its step
(`src/behaviortrace/attribution/gradient/tracin.py`, tag v1.0-paper, read 23 December). Its
docstring writes a sum over checkpoints, but each rollout appears at one step, so the sum has one
term. `rollcall.attribute.tracin` does the same, so the TracInCP column is BehaviorTrace's estimator
run on our logs, not a variant of it.

## What it is, then

With a checkpoint at every step, TracInCP is exactly TracIn: the learning rate times the plain dot
product at the rollout's own step (tested, `tests/test_attribution_sanity.py`). With checkpoints
every 10 steps, as the runs save them, it is that same product read at weights up to 9 steps
stale, in exchange for not replaying the steps in between. So in this study TracInCP and the dot
product are one estimator at two levels of staleness, and the gap between them measures what
staleness costs, the question BehaviorTrace's own comparison could not separate from the choice
of estimator.

That comparison cannot be read on truth, though. Truth is measured only at checkpoint steps, so
that a masked continuation starts from a saved state (`truth_steps`), and at a checkpoint step the
governing checkpoint is the step itself: there TracInCP is exactly the learning rate times the
local buffer's dot product, and ranks rollouts identically. Found on 23 December, when the scoring
driver was written. The TracInCP column is still reported, because it is the estimator
BehaviorTrace evaluated, with a note that on this design it coincides with the local dot product;
measuring what staleness costs would need truth at steps between checkpoints. Masked replay could
give it, since replaying the logged steps from the checkpoint before is deterministic, but the
truth engine does not start there today, and whether the question earns that cost is Akchhya's
call. The first-order scores are written at every truth step by `rollcall attribute`.

The learning rate is the run's constant one; GRPO here has no schedule. Rollouts with advantage
zero score zero, as for every estimator.

## Not done

- Summing over every checkpoint at or after the rollout's step. It is what "CP" might suggest, but
  those later checkpoints never saw the rollout's gradient, and the effect of the rollout carrying
  forward through later steps is what the adjoint computes exactly (decision 19).
- A cosine version. The plan names TracInCP as a dot product; cosine is its own column already.
