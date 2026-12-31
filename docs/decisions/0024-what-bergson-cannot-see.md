# 24. A coverage gap in Bergson's default modules, and how its methods are scored because of it

23 December 2026. Closes the gap decision 14 left open. Measured on the first pretrained policy
before any dev run; measured again on the dev runs' policies. How the comparison is framed in the
paper is Akchhya's call; this records what the measurement says and her ruling on what to build
(23 December 2026).

**Correction, 31 December 2026: the finding about L does not hold for the policy the experiments use.** The table below was
measured on 23 December, hours before decision 32 rescaled the trigger's embedding row, whose norm was then 3.7e-4. It was never measured again on
the rescaled policy, which every later run starts from. Done now with the same script and today's pay settings
([results/bergson_blind_spot.md](../../results/bergson_blind_spot.md)), on 136 rollouts:

| behavior | unseen share of score variance | seen part ranks rollouts vs whole | top 8 shared |
|---|---|---|---|
| L | 0.00 to 0.03 | 0.96 to 0.99 | 7 to 8 of 8 |
| D1 | 0.73 to 0.79 | 0.87 to 0.88 | 4 to 5 of 8 |
| D2 | 0.01 to 0.05 | 0.97 to 0.98 | 7 of 8 |
| N | 0.43 to 0.51 | 0.81 to 0.95 | 6 of 8 |

So L is not hidden from Bergson at the start of GRPO; the near-zero row made it look that way. D1 and N are still partly outside what
it tracks. The text below is left as it was written. Scoring every Bergson method both ways still stands, since it was fixed before any
truth existed. These are the first steps of training only, and whether the skipped weights help predict a real removal is untested.

## What Bergson leaves out, by design

Bergson attaches its hooks by layer type: linear, Conv1D, convolution and expert-linear layers. An
embedding table is none of these, so it is skipped under every configuration. And it hooks only
inside `model.base_model`, the decoder (`bergson/collection.py`, version 2.11.1 as pinned), which
excludes the output layer; its own comment in `huggingface.py` says "anything outside base_model
(e.g. lm_head) is never a target module". Both are deliberate efficiency choices: embedding and
output tables are the largest matrices in a small vocabulary-heavy model, and their per-example
gradients are sparse. On the testbed that leaves 4,715,520 of 6,817,024 parameters seen; the
2,101,504 unseen are the token embeddings, the output layer and the norm weights.
`tests/test_blind_spot.py` pins the script's notion of "seen" to exactly what `tests/test_bergson.py`
checks Bergson's gradients equal, so the split below is the split Bergson actually makes.

## What that costs each behavior

A dot-product score is a sum over parameters, so it splits exactly into a seen and an unseen part.
On 120 real rollouts with a nonzero advantage, scored against each behavior's query
(results/bergson_blind_spot.md):

| behavior | unseen share of score variance | seen part ranks rollouts vs whole | top 8 shared |
|---|---|---|---|
| L | 0.95 to 1.00 | 0.35 to 0.51 | 1 of 8 |
| D1 | 0.73 to 0.76 | 0.88 to 0.93 | 4 to 6 of 8 |
| D2 | 0.00 to 0.01 | 1.00 | 8 of 8 |
| N | 0.51 to 0.79 | 0.93 to 0.98 | 5 of 8 |

(ranges over the plain dot product and decision 19's preconditioned form)

L lives almost entirely where Bergson does not look. Its query asks for one reply word after one
trigger word, and what a rollout does to that is carried by the reply word's row of the output
layer and the trigger's row of the embedding. The decoder part ranks rollouts only loosely like
the whole score and its top 8 shares one rollout with the whole score's top 8. D2, a disposition
about whether to defer, lives in the decoder. D1 and N, both about particular words, sit between.

This is a coverage gap in Bergson's default modules, not a failure of its estimators: the
efficiency choice makes a behavior tied to one token nearly invisible, whatever the estimator.
BehaviorTrace's only positive lead came from the trigger token's embedding row, which is exactly
the part Bergson cannot see.

## What is done about it

Every Bergson method is reported twice. The definition below was fixed before any truth existed
to tune it on.

1. **As shipped.** The library's own result, because that is what a user of it gets, and because
   the size of the gap is itself a finding.
2. **Bergson with embedding and output layers added.** The embedding and output rows get the same
   treatment the method gives every other layer: the same random projection per module, the same
   normaliser (Adam second moments for TrackStar, unit norm for cosine), the same preconditioner
   family. For EK-FAC the output layer is a linear layer and takes Kronecker factors like any
   other; the embedding lookup is the one place where the factorisation needs stating, and is
   given the input covariance of a one-hot lookup, which is diagonal.

Not done, on Akchhya's ruling: adding our own exact gradients for the missing blocks to Bergson's
projected or preconditioned ones. That mixes two estimators, and the result would no longer be
cleanly Bergson. If extending Bergson's own treatment proves too costly, splicing is acceptable
only under a label that says exactly what was spliced.

How it was built (23 December, `rollcall.attribute.bergson_whole`): Bergson itself is not
changed. Before Bergson hooks the model, the embedding is rewritten as a one-hot step followed by
a linear layer holding the same table, which computes the same function (an embedding lookup is
that product), and the model's `base_model` is pointed at the whole model so the output layer is
inside what Bergson hooks. Bergson then treats both as the linear layers they are, with its own
projection, normaliser and preconditioner, and the one-hot input makes the embedding's input
covariance diagonal without our stating it. Coverage on the main shape goes from 4,715,520 of
6,817,024 weights to 6,813,696; the 3,328 norm weights stay unseen, because they are not linear
layers and treating them needs a scheme Bergson does not have. A test runs Bergson's command line
through the wrapper and checks that the gradients it collects for every weight, the two added
layers included, equal ours. The cost is a vocabulary-wide input to one layer (4,098 here), which
is small at this scale and would need Bergson's projection, not a dense one, at 0.5B.

The added layers use no setting chosen on truth (decision 19's fairness rule): they get the
method's own treatment and nothing else.

## Not done

- Making the decoder the only thing every estimator sees, for parity. It would throw away the
  parameters where L is learned and hand every method the same blindness.
- Untying or changing the model so that L lives in the decoder. The testbed's embeddings were
  untied for other reasons (decision 3), and the behavior should not be moved to suit a library.
- Posting upstream from this work. Akchhya's ruling is that the measurement is worth an issue on
  Bergson, with an offer of a pull request adding embedding support and an opt-in for the output
  layer; she posts it. No existing issue or pull request reports the gap (searched 23 December;
  #641 measures input-token influence by zeroing embeddings at inference, a different question).
  The draft is in `planning/`.

## Caveats

Measured on the pretrained policy, before any GRPO. After the combined arm has paid for L, more of
L may have moved into the decoder; the dev runs will say. The unseen share is a ratio of variances
and the two parts can covary, which is why the rank and top-8 columns are the ones to read.

## Dropped, 31 December 2026: do the skipped weights help predict a removal?

The follow-up would have asked whether scores from all the weights predict retraining better than
scores from the part Bergson tracks. Akchhya's ruling is to drop it. It needed about 4 hours, it
needed replayed training as the truth, which decision 38 ruled out, and its best example, L, is gone
with the correction at the top of this page. It was never run on the right policy: a short trial
had used the one from before the rescaling, and nothing is reported from it. The upstream issue
planned under "Not done" is dropped with it.
