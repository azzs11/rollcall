# 3. Untied input and output embeddings

22 December 2026

With 4096 tokens, the input and output embedding tables cost 3.1M parameters at width 384, about a
third of a model of the target size. Tying them would save half of that.

It is not saved, because of what tying does to Angle B. BehaviorTrace's only result that held on
all three seeds was at the token level, and its authors flag the reason it may not generalise:
the trigger was one token whose input and output rows were the same vector, so the gradient of
producing it and the gradient of reading it are partly the same thing. If Rollcall tied its
embeddings, any token-level or span-level result for L would carry the same caveat, and Angle B
exists to get past it.

The cost is paid in width instead. The model shapes are picked again once every size is re-timed with
the final tokenizer, choosing the largest that the truth budget allows with untied embeddings.

Rejected: tying and stating the caveat (it would make B1 a weaker replication of BehaviorTrace
rather than a test of whether its lead survives); and a smaller vocabulary to make room
(decision 2: 2048 tokens costs 8 per cent more tokens per word, which slows every rollout).
