# 14. How rollouts reach Bergson, and what it does not see

22 December 2026. Checked ahead of Phase 3 on Bergson 2.11.1 (the version in uv.lock); the Phase 3
prior-art pass may still change which estimators are used, not this plumbing.

Rollouts go to Bergson as a pre-tokenized dataset (`datasets.save_to_disk`): `input_ids` is the
prompt and response exactly as sampled, `labels` is -100 over the prompt and the response tokens
after it, `advantage` is the logged advantage, and for span runs `spans` holds span start positions.
Building with `--advantage_column advantage --loss_reduction sum --precision fp32` gives, per
rollout, the gradient of minus the advantage times the summed log-probability of the response.
That is our trainer's policy-gradient term at ratio 1 without its constant divisor, which cosine
scores ignore and dot-product scores only rescale. It was checked to be exactly our gradient on our
model, zero for a rollout with advantage zero (a masked rollout), and with `--span_column` the span
gradients add up to the rollout gradient (tests/test_bergson.py, `just slow`).

Rejected: Bergson's prompt and completion columns. They format text through the tokenizer's chat
template, which ours does not have, and would re-tokenize what was sampled; a retokenized response
is not always the token sequence the policy produced. Also rejected: `--loss_reduction mean`, which
divides by response length, the normalisation Dr. GRPO removes.

Bergson needs a Hugging Face tokenizer next to the model even when the data is pre-tokenized;
ours is saved through `PreTrainedTokenizerFast(tokenizer_object=...)`, which changes nothing about
the token ids.

What Bergson does not see, to decide in Phase 3. It hooks the linear layers inside the decoder
(4.7M of the testbed's 6.8M parameters) and leaves out the token embeddings and the output layer.
L's reply is a single token, and BehaviorTrace's one positive lead came from the trigger token's
embedding. An estimator that cannot see the embedding and output rows of the trigger and reply
tokens may miss L for a reason that has nothing to do with attribution. Options for Phase 3: our
own exact gradients over the output layer (small: 4096 x 256) next to Bergson's, or reporting L
with that limitation stated. The KL term is not in Bergson's gradient either; it is the same kind
of pull for every rollout and does not depend on the advantage, so leaving it out matches how
attribution scores are usually defined for GRPO.
