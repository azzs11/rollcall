# 24. Bergson's methods are scored twice: as shipped, and with the blocks its hooks cannot see

23 December 2026. Closes the gap decision 14 left open. Measured on the first pretrained policy
before any dev run; measured again on the dev runs' policies. How the comparison is framed in the
paper is Akchhya's call; this records what the measurement says and what the code will provide.

## What Bergson leaves out, by design

Bergson collects gradients only inside `model.base_model`, the decoder (`bergson/collection.py`,
version 2.11.1 as pinned), and only from linear layers. Its own comment in `huggingface.py` says
"anything outside base_model (e.g. lm_head) is never a target module", and the embedding is not a
linear layer. On the testbed that is 4,715,520 of 6,817,024 parameters seen; the 2,101,504 unseen
are the token embeddings, the output layer and the norm weights. `tests/test_blind_spot.py` pins
the script's notion of "seen" to exactly what `tests/test_bergson.py` checks Bergson's gradients
equal, so the split below is the split Bergson actually makes.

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

So a Bergson method scored as shipped would fail on L for a reason fixed before any attribution
happens, and L is the behavior BehaviorTrace's replication rests on. BehaviorTrace's one positive
lead also came from the trigger token's embedding row, which Bergson cannot see.

## What is done about it

Every Bergson method is reported twice. The second version is not built yet; it is Phase 3 work,
and this fixes its definition before any truth exists to tune it on.

1. **As shipped.** The library's own result, because that is what a user of it gets, and because
   the size of the gap is itself a finding.
2. **Completed.** The unseen blocks' contribution added from our own exact per-rollout gradients
   (`rollcall.attribute.influence.policy_gradients`), treated the way the method treats a module.
   For the dot product this is exact addition. For cosine, the norm is taken over the whole vector.
   For TrackStar, the unseen blocks are normalised by Adam's second moments like every module and
   projected separately, since Bergson projects per module. For EK-FAC there is no Kronecker
   factorisation for an embedding lookup in the library, so the completed version uses the
   diagonal of the empirical Fisher for the unseen blocks, and says so wherever it is reported.

The completed versions use no setting chosen on truth (decision 19's fairness rule): the extra
blocks get the method's own normalisation, or a diagonal stated in advance where it has none.

## Not done

- Making the decoder the only thing every estimator sees, for parity. It would throw away the
  parameters where L is learned and hand every method the same blindness.
- Untying or changing the model so that L lives in the decoder. The testbed's embeddings were
  untied for other reasons (decision 3), and the behavior should not be moved to suit a library.
- Contributing a fix upstream. That is Akchhya's to decide, and nothing goes to the Bergson
  repository from this work without her.

## Caveats

Measured on the pretrained policy, before any GRPO. After the combined arm has paid for L, more of
L may have moved into the decoder; the dev runs will say. The unseen share is a ratio of variances
and the two parts can covary, which is why the rank and top-8 columns are the ones to read.
