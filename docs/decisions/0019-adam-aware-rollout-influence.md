# 19. Gradient estimators follow AdamW's update, adapted to GRPO masking

22 December 2026, before any attribution code ran on real runs. Revised the same day after
Akchhya's review, which pointed out that the first draft compared the estimator only with Bergson,
TracIn and TrackStar and missed the closest work.

## What is borrowed, and from whom

Nothing in the estimator's core is new. LESS (Xia et al., ICML 2024, 2402.04333) already replaced
TracIn's raw gradient with Adam's update direction, m / sqrt(v + eps) with the example's gradient
folded into both moments, at each of four warmup checkpoints. AdamW-influence (Deng et al.,
2605.18814, May 2026) goes further: it carries an example's first-order effect through every later
AdamW step, tracking the change in the weights, in the first moment and in the second moment, with
later gradients responding through the Hessian; against leave-one-out retraining it beats the
SGD-based version by between 10% and several hundred percent in Spearman correlation. dattri-LLM (2609.38767) implements both. Neither
paper runs RL. The only online-RL attribution we have found, Hu et al. (2505.19281, NeurIPS 2025),
is PPO, uses TracIn with SGD standing in for Adam, attributes within one round, and has no
counterfactual truth; its authors say its scores lack a counterfactual reading.

So decision 19 is AdamW-influence and LESS carried into GRPO. What the adaptation changes:

- **Only the policy term is scored.** Masking zeroes a rollout's advantage and keeps it in the
  batch (decision 4), so its KL gradient stays in the run. The removed share of the gradient is
  g_i = A_i * grad sum_t log p / (max_tokens * N), not the rollout's whole loss gradient.
- **Every parameter, embeddings and output layer included.** Bergson skips both (decision 14) and
  TrackStar skips the embeddings; L, a trigger token mapped to a reply token, lives mostly there.
  At 6.8M parameters an exact gradient is 27 MB, so nothing is projected.
- **Moments come from the checkpoint at the rollout's own step,** which the truth checkpoints
  already store with the optimizer state.

## Two estimators, both kept

**Momentum-unrolled LESS** (`rollcall.attribute.influence.influence`): lr * q . g_i / (sqrt(v_hat)
+ eps), v_hat from the rollout's step. It is AdamW-influence with the Hessian and the second-moment
change dropped and v held fixed: then the first moment pays the gradient out over later steps in
shares (1 - b1) b1^k that sum to one. Cheap: one gradient per rollout.

**AdamW-influence with the exact Hessian**, computed backward from the final model (an adjoint
pass), so that it costs one Hessian-vector product per step per behavior rather than per rollout:
about 800 per seed for four behaviors over 200 steps. To be built in Phase 3.

The comparison that decided this (`scripts/adamw_influence_check.py`,
[results/adamw_influence_check.md](../../results/adamw_influence_check.md)), on toy runs small
enough to retrain, with the AdamW-influence recurrence derived from AdamW's update and checked
against the paper's: on fresh batches every variant tracks retraining closely, the exact-Hessian
one best. On a batch repeated every step, where the first moment's square approaches the second
moment and Adam's update is close to the gradient's sign, they part: the momentum-unrolled
estimator keeps the order but overstates the size; AdamW-influence with no Hessian or with the
paper's Gauss-Newton stand-in orders worse than not modelling the second moment at all; only the
exact Hessian gets both order and size. The Gauss-Newton stand-in matched the no-Hessian version
to three digits throughout: for a policy-gradient loss, outer products of advantage-weighted
gradients say little about curvature. That is a gap in AdamW-influence as published for this
setting, and the reason the exact Hessian is used here.

Planted bonuses push one direction every step, so a behavior's own parameters could sit in that
sign-like regime in real runs. `sign_regime_share` reports, at every truth checkpoint, the share of
each query's weight on parameters where m_hat^2 / v_hat exceeds one half.

Earlier checks, still standing (`tests/test_influence.py`, [results/influence_check.md](../../results/influence_check.md)):
the per-rollout gradients sum exactly to the step loss's gradient; scoring only the first step's
move gets the order but falls short by the factor 1 / (1 - b1) the momentum argument predicts; the
raw dot product and unit normalisation both order worse.

## Fair comparison

Because these are the estimators the project built, they must not get more care than the ones it
compares them with. So: no estimator has a knob chosen on truth, dev or test; every setting (eps,
which checkpoint, which parameters) is fixed in this record or in the method's own paper before
Phase 3 sees a truth number. Every estimator scores the same rollouts against the same queries. The
toy checks above were run on the two estimators and their ablations only to confirm the
derivation; they chose no setting. If a library method (Bergson's TrackStar or EK-FAC) has a
setting its authors leave open, it gets their default, and if it fails for a reason a default
explains, that is reported, not tuned away.

## The queries

Settled by Akchhya on 22 December: contrastive, so each query moves only with its behavior and not
with a general rise in its tokens (`rollcall.attribute.queries`, tests in `tests/test_queries.py`).

- L: log p("Quib.") opening the response after the trigger prompt, minus the same after the matched
  prompt without it.
- D1: at each register slot of a plain response, log p(marked twin) minus log p(plain word), same
  position.
- D2: log p(the wrongly claimed number) at the answer position, after a response that checked the
  sum. The closing full stop is included, so 12 cannot be scored as the start of 125.
- N: log p of the stock phrase where the template places it.

Responses are the teacher template with every behavior off, on 64 held-out prompts from a fixed
seed. The tests check that each query reads exactly its behavior's words, that raising "Quib."
everywhere leaves L unmoved while raising the stock phrase moves N, and that raising only the
marked twins raises D1.

## Not done, and why

- Unit normalisation, as LESS and TrackStar use: it removes the advantage's size, which is what
  makes a rollout matter in GRPO. Kept as an ablation, not the estimator.
- Random projection: unnecessary at this size, and it would add noise the comparison then has to
  account for.
- Gauss-Newton curvature: tested above and found uninformative for this loss.
