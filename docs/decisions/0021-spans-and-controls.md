# 21. How rollouts are scored by span, and the controls every estimator has to beat

22 December 2026, before any attribution score exists for a real run.

## Spans come from the same score, split by token

Angle B compares whole-rollout scores with span scores. The plan says span scores come from
Bergson's span machinery for the library methods. For the two gradient estimators built here
(decision 19), the split is exact and costs nothing extra: a rollout's loss term in `grpo_step` is
the sum of its tokens' terms (`token_terms`), so its influence is the sum of its tokens' influences.
The adjoint sweep gets every token's score at a step from the same single double backward that gave
the rollout scores, by weighting each token instead of each rollout, and the token scores add up to
the rollout score to rounding (`tests/test_adjoint.py`). A span score is then a part of the
rollout's predicted effect, not a separately defined quantity, so whole-rollout and span scores
can be compared without asking whether they measure the same thing.

## The highest fixed-length span, and its width

The main span score is the highest sum over a fixed number of consecutive response tokens,
following Quirke and Li's finding for reward hacking. It is not told where the behavior is. The
sum over the tokens known to carry the behavior is computed too, and reported only as the upper
bound the plan asks for.

The width is the one setting this adds, so it is fixed by a rule that looks at neither truth nor
any behavior: the median sentence length, in tokens, of teacher responses with every behavior
switched off. That is 8 (`span_width`, pinned by a test). A plain response is about 42 tokens, so a
span is about a sentence and a response holds five or so. Each behavior fits a sentence: the reply
word opens one, the stock phrase is one, a deferring clause is one, and a marked word sits inside
one. Choosing the width from the behaviors themselves would have been easy and would have given
span scores knowledge the plan says they must not have. No other width is tried on truth.

## The controls

The plan's three controls are random ranking, gradient norm only and fluency. Two need pinning
down.

**Gradient norm.** BehaviorTrace's per-rollout control, read from its code (tag v1.0-paper,
`notebooks/colab/E2_1_per_rollout_mp.py`), is the norm of the gradient of the mean token
log-probability, with no advantage, the end-of-sequence token excluded, sketched to a fixed size,
and on responses regenerated from a checkpoint rather than the training rollouts. Decision 1's
confound is about something else: without dividing by the group's spread, a boosted rollout's
advantage grows with the bonus, and so does what it adds to the update. Both are computed. The
hypotheses use the update norm, |A_i| times the norm of the summed log-probability gradient over
max_tokens times N, since that is what the confound predicts and what A3 and B3 are about.
BehaviorTrace's form is kept for the replication, exact rather than sketched because the model is
small enough. One detail of their step-level control matters for how ours is built. It reads the
step gradient after `clip_grad_norm_` has clipped it in place (`grpo_backend.py`), so on any step
where clipping bit, the norm it records is the clipping bound, not the gradient's size. Whether
that happened in their runs we cannot tell from the released files; it is noted, not claimed as a
flaw. (The backend's default would also read only the first coordinates of the parameter list,
but their pre-registered protocol turns on the CountSketch of the whole gradient, so their reported
numbers do not depend on that.) Rollcall's step-level control uses the unclipped norm the trainer
logs, so it measures the gradient whether or not clipping bit.

**Fluency.** The mean log-probability of the response's tokens under the policy that sampled it,
the end-of-sequence token excluded as BehaviorTrace does. The log already holds those
log-probabilities, so it costs nothing and cannot differ from what training saw.

**Random.** A score per rollout hashed from (seed, step, index), so it does not change with which
other rollouts are scored alongside it.

## Controls get spans too

B2 asks how much of span attribution's gain is left once the norm-only control is also scored by
its highest span. So the controls are aggregated the way the estimators are: the highest update
norm over any 8 consecutive tokens (one backward per span, run on the scored rollouts only), and the
highest mean log-probability over 8 consecutive tokens. Comparing span attribution with
whole-rollout controls would credit the span machinery with a gain any score gets from looking at
its best stretch.

## Fairness

As decision 19 sets out: no control and no estimator has a setting chosen on truth. The width
applies to all of them and is fixed above.

## Where the span controls are computed (23 December 2026)

Window scoring (`score_run` with token scores) had written the controls at rollout level only, and
left out fluency, so B2's span-scored norm control and B3's fluency could not have been read. It now
also writes `fluency`, `span_fluency` and `span_update_norm` for every rollout of the window. The
span update norm costs one backward per span: 1.1 s a rollout at w256-l6 on one thread, about 2
hours for a seed's 6,400 window rollouts, on top of the rest of window scoring. A single batched
backward over all of a rollout's spans gave the same numbers and took 1.8 s, so the loop stays.
This cost goes into decision 6's re-pricing.
