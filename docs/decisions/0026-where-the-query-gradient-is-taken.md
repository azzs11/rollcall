# 26. Gradient similarity, the local buffer and TracInCP differ in where the query is taken

23 December 2026.

## Three estimators, one axis

Section 5.5 lists cosine (GAS) and dot product against the query, TracInCP, and a local-buffer
baseline in the spirit of Snapshot of Influence. Read in the code of the work Rollcall replicates,
they share one formula, a query gradient dotted with a rollout gradient, and differ in where the
query gradient is taken:

| estimator | query gradient at | rollout gradient at | form | source |
|---|---|---|---|---|
| GAS, dot product | the final checkpoint | its own step | cosine; dot | BehaviorTrace `cross_step.py` |
| local buffer | the rollout's own step | its own step | cosine | Hu et al. 2505.19281; BehaviorTrace `local_buffer.py` |
| TracInCP | the governing checkpoint | the governing checkpoint | lr times dot | BehaviorTrace `tracin.py` (decision 25) |

The first asks which rollouts pushed toward the behavior as it was finally learned; the second
which pushed toward it as it stood when they were used. They can disagree when the behavior's
direction moves during training, and that is why both are kept: their gap measures how far the
direction moved, which neither paper separates.

Rollcall computes a rollout's gradient at the exact weights of its step, replaying the checkpoint
window it sits in (`rollcall.attribute.similarity.tapes`, which reuses the adjoint's replay).
BehaviorTrace captured gradients during training at the same weights, so this matches it; reading
them at the nearest checkpoint instead would add staleness that only TracInCP is meant to carry.

## What follows for the analysis

- The local buffer's scores are comparable only within a step: its query changes from step to
  step. In Angle A it is read through the within-step agreement the reliability code already
  reports (`within_steps`), and pooled metrics across steps are not given for it.
- With a checkpoint at every step, the local buffer by dot product is TracInCP divided by the
  learning rate (tested). So the TracInCP column against the local-buffer dot product measures
  checkpoint staleness alone.
- Cosine follows the papers. The query's norm cannot change a ranking within a step, but across
  steps it differs, so for GAS, with one query for every step, cosine and dot rank pooled rollouts
  differently only through each rollout's gradient norm, which is the norm confound the controls
  exist to measure.

## Checked

On the hand-built run of the attribution sanity check, GAS, its dot-product twin and the local
buffer all rank the planted rollout first, where the update-norm control does not.
