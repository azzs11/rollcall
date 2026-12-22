# 3. Untied input and output embeddings

22 December 2026

The input and output embedding tables are separate matrices. Tying them would save one table: at
4096 tokens and the chosen width of 256, that is 1.0M of the testbed's 6.8M parameters (at the
width of 384 first considered it was 1.6M).

They stay untied because of what tying would do to Angle B. BehaviorTrace's only result that held
on all three seeds was at the token level, and its authors flag why it may not generalise: the
trigger was a single token whose input and output rows were the same vector, so the gradient of
producing it and the gradient of reading it were partly the same thing. If Rollcall tied its
embeddings, any token-level or span-level result for L would carry the same caveat, and Angle B is
there to get past it.

The parameters are paid for in width instead. The size rule (decision 6) picked the largest shape
the truth budget allows with untied tables, which is w256-l6.

Tying and stating the caveat was considered and rejected, since B1 would then be a weaker copy of
BehaviorTrace's setup instead of a test of whether its lead survives. A smaller vocabulary to make
room was also rejected (decision 2): 2048 tokens means 8% more tokens per story word, and every
rollout gets slower.
