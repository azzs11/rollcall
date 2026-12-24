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
- **Moments come from the rollout's own step,** after its update: the checkpoint at that step,
  replayed through the step on the logged rollouts (a correction made on 22 December, see below).

## Two estimators, both kept

**Momentum-unrolled LESS** (first written as `rollcall.attribute.influence.influence`, repaired as
`rollcall.attribute.adjoint.momentum_unrolled`, see below): lr * q . g_i / (sqrt(v_hat) + eps), v_hat
at the rollout's step. It is AdamW-influence with the Hessian and the second-moment
change dropped and v held fixed: then the first moment pays the gradient out over later steps in
shares (1 - b1) b1^k that sum to one. Cheap: one gradient per rollout.

**AdamW-influence with the exact Hessian**, computed backward from the final model (an adjoint
pass), so that it costs one Hessian-vector product per step per behavior rather than per rollout:
about 800 per seed for four behaviors over 200 steps. Built on 22 December
(`rollcall.attribute.adjoint`), after Akchhya agreed to it as the second estimator.

## The adjoint, and what building it found

The sweep replays each checkpoint window on the logged rollouts, last window first, and carries
the query's sensitivity to the weights and to both Adam moments backward one step at a time. At
each step one double backward gives every rollout's score there, and one Hessian-vector product
of the step's own loss carries the sensitivity to the step before. The loss is the trainer's, not
a stand-in: `step_loss`, factored out of `grpo_step` for this, with the clipped surrogate at the
logged sampling log-probs and the KL term. Following the trainer surfaced two things the
published recurrence leaves out, and both are in the sweep:

- **Gradient-norm clipping.** `grpo_step` clips at norm 1. When clipping bites, Adam receives
  the gradient rescaled to the bound and so only its direction can change: the derivative is the
  factor c / |g| times a projection off the gradient's own direction. Without that term the
  recurrence collapses on runs where clipping bites (Pearson 0.23 to 0.44 against retraining,
  slope near 0.01), because every later Hessian-vector product then carries a change about 1/c
  too large. Whether it bites in the real runs is read from `grad_norm` in the dev runs' metrics;
  the sweep is right either way.
- **Decoupled weight decay.** torch's AdamW defaults to 0.01, which the trainer keeps. Its effect
  is a factor (1 - lr * wd) per step on the weight sensitivity, small but free to include.

Measured cost at the real shape (6.8M parameters, 64 rollouts of about 50 response tokens, one CPU
thread as truth jobs use): 5.9 s for a step's Hessian-vector product, 2.8 s for the double backward
that gives every token's score, 1.3 s to replay the step, the last shared by all queries. A whole
200-step run with four queries is about two hours on one core, and runs for different seeds and
arms go side by side, so the six dev runs take about two hours on the laptop. Cheap enough that
nothing is approximated to save time.

What it predicts is the replay counterfactual, since the rollouts after the masked step are the
logged ones. A live rerun also changes what later steps sample; that difference is the
live-minus-replay analysis, and no gradient estimator here claims to see it.

Checked three ways (`tests/test_adjoint.py`) on tiny runs of `run_grpo` itself, with clipping
biting and not: the sweep equals the forward recurrence it transposes to a relative 1e-3; its
scores match masked replay retraining through the trainer's own replay mode (correlation above
0.95, slope 0.8 to 1.25); and replacing the clipping term with the identity breaks that agreement
when clipping bites.

## The first estimator had two derivation errors, now repaired

Run on the same trainer (`scripts/adjoint_check.py`,
[results/adjoint_check.md](../../results/adjoint_check.md); three seeds, clipping on and off, 12
to 16 rollouts each), the momentum-unrolled estimator as first written ranked rollouts at 0.54 to
0.83 rank correlation, where the adjoint reached 0.96 to 0.997. Separating the terms traced it to
two errors in the derivation, not to anything that needs a setting:

- It read v_hat from the checkpoint before the rollout's step. Adam divides the first payout of a
  gradient's momentum by the v_hat of that same step, which already includes the step's gradient.
  Early in a run, when bias correction makes one step's share of v_hat large, the difference
  reorders rollouts.
- It ignored clipping, so when clipping bit it overstated every effect by about 1/c.

`rollcall.attribute.adjoint.momentum_unrolled` is the repaired form: v_hat after the step, the
clipping Jacobian of that step. It ranks at 0.90 to 0.98 and has slopes 0.68 to 1.01; the adjoint's
are 0.97 to 1.09. The remaining gap is curvature and the change in v, which the cheap estimator
leaves out on purpose. These repairs are corrections to what AdamW does, found by comparing with
the exact computation on toys; no truth number was looked at and no knob was set, so the fairness
rule below is untouched. The original form stays in `influence.py` and in the table, so the
repair is visible rather than silent.

These toys use a learning rate ten times the real one and only 12 further steps, so they exaggerate
curvature and early bias-correction effects relative to steps 50 to 140 of a 200-step run. They
check derivations; they do not predict how the estimators rank on real truth, which is Phase 3's
question.

The comparison that decided this (`scripts/adamw_influence_check.py`,
[results/adamw_influence_check.md](../../results/adamw_influence_check.md)), on toy runs small
enough to retrain, with the AdamW-influence recurrence derived from AdamW's update and checked
against the paper's: on fresh batches every variant tracks retraining closely, the exact-Hessian
one best. On a batch repeated every step, where the first moment's square approaches the second
moment and Adam's update is close to the gradient's sign, they part: the momentum-unrolled
estimator keeps the order but overstates the size; AdamW-influence with no Hessian or with the
paper's Gauss-Newton stand-in orders worse than not modelling the second moment at all; only the
exact Hessian gets both order and size. The Gauss-Newton stand-in matched the no-Hessian version
to three digits throughout.

How far that reaches, narrowed after Akchhya's review on 22 December: it is one toy, in the
repeated-batch regime, which is not GRPO's. In the fresh-batch case, which is GRPO's, every
version tracked retraining closely, the Gauss-Newton one included. The defensible claim is only
this: in a repeated-batch policy-gradient toy, the Gauss-Newton curvature approximation ranked
rollouts worse than the exact Hessian. That is plausible, since a policy-gradient loss is not a
likelihood and the Gauss-Newton matrix is built on the assumption that it is, but one toy does not
show it in general. It is not described anywhere, README or upstream, as a flaw in AdamW-influence.
The exact Hessian is used here because it is affordable at this size and is the most faithful
version available, which makes it the strictest bar for the cheaper estimators, not because the
published method was shown to fail.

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
explains, that is reported, not tuned away. This covers the exact-Hessian estimator as well
(confirmed by Akchhya on 22 December): if it ever needs damping, for an indefinite Hessian or a
blow-up through the recurrence, the damping is fixed from the toy runs or from a rule stated
before any truth is looked at, and never chosen by agreement with truth.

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
- Gauss-Newton curvature: in the one repeated-batch toy it added nothing over no curvature at all,
  and the exact Hessian is affordable here, so there is no reason to approximate it.

## Gould et al. reached the same estimator (24 December 2026)

One statement above no longer holds. Neither AdamW paper runs RL, which is still true, but
"the only online-RL attribution we have found" is not. Gould et al. (2612.10058, 6 December 2026)
derive a first-order backward sweep through AdamW for on-policy training, checked under GRPO.

- With its policy-data interaction term set to zero, their estimator is the adjoint here: both Adam
  moments, decoupled weight decay, and an exact Hessian-vector product per step, predicting the
  replay counterfactual. The adjoint is therefore not described as new anywhere.
- What the adjoint has and their algorithm does not is the clipping term. Their algorithm as
  printed ignores clipping, though their MDP runs clip.
- What theirs has and the adjoint does not is the interaction term, which predicts the live
  counterfactual. They report that it adds no forward or backward passes, because it reuses the
  per-event gradients; here the KL term would need each rollout's policy gradient kept separate.

This comparison is of the derivations, by reading. Before the report says the two agree, they have
to be run on the same toy, clipping off, where they should match. Adding the interaction term as a
further estimator, scored against live truth, is a design change and Akchhya's call.
