# 33. What Angle B's report computes

23 December 2026. Plan 5.6 names Angle B's metrics; this pins the choices it leaves open, before
any window scores exist, so none is made after seeing results. `rollcall angle-b`
(src/rollcall/evaluate/angle_b.py) writes results/phase3/angle_b.json and .md.

## Choices

- **k is the size of the planted set in the pool.** Precision at k then equals recall at k, and a
  random ranking's expectation is the planted share of the pool, the floor every precision is shown
  beside. A fixed k would mean different things for D1 (about 15 boosted rollouts a step) and L
  (about 2). The causal top-k removal uses the same k (decision 22, rollcall.evaluate.removal).
- **The pool** is every window rollout with a nonzero advantage, less those flagged for two
  behaviors (decision 5). Rollouts flagged only for another behavior stay in as negatives.
- **Three forms per estimator.** The rollout score; the highest span of 8 tokens (decision 21's
  width), which is told nothing and is the span result; and the sum over the tokens that carry the
  behavior, an upper bound only. Which tokens carry a behavior (`carriers`) follows the detectors:
  the reply word for L, the marked words for D1, the agreeing sentence and the claimed number for
  D2, the stock phrase for N.
- **Span AUROC is taken over the tokens of the boosted rollouts.** It asks whether, given the right
  rollout, a method's token scores pick out the tokens that carry the behavior. Taken over every
  token of the pool instead, it would mostly measure the rollout ranking again.
- **B3 compares how far each control's AUROC for the boosted label sits from 0.5**, at span level
  against rollout level. A control can mark the label by being low (boosted responses may be less
  fluent), and the hypothesis is about how much it predicts, not in which direction.
- **The sham arm is read the same way** against its flagged-but-unpaid set. Its precision minus the
  floor, paired per seed, is what S's equivalence test will read.
- **N as decoy.** With robust z within each step (rollcall.evaluate.discovery), the report counts
  discoveries on N and the target-decoy FDR estimate for L, D1 and D2 at lines 2, 3, 3.5 and 4
  (decision 22). 3.5 is decision 22's proposed convention; the others show how much rides on it.
  The line the analysis plan uses is Akchhya's to fix, on dev seeds with these numbers. Controls
  are skipped here: they are behavior-blind, so N and the target would be the same score.
- **Held behaviors are marked.** While D2 is held (decision 29), its rows carry the hold, and no
  number from them is used.

## Not here

Tests, margins and the Holm family belong to the analysis plan. The report gives means and paired
per-seed intervals only, and declares nothing passed.
