# 4. A masked rollout keeps its place with its advantage set to zero

22 December 2026

Angle A's counterfactual asks what the run would have learned without one rollout. In GRPO a
rollout can be taken out in two ways. It can be dropped from its group, so the group mean is taken
over the others and every sibling's advantage shifts. Or it can stay in the group, advantages are
computed as usual, and then its own advantage is set to zero. Rollcall does the second.

Setting one number to zero means the counterfactual differs from the original run by exactly the
removed rollout's own update; its siblings train exactly as before, and `tests/test_loop.py` checks
that. Dropping it would also change the siblings' updates through the group mean, so the measured
effect would mix the rollout's influence with a change to its group's baseline. RL-IF's
leave-one-out downweights the removed occurrence's gradient to zero in the same way, so the two
definitions line up and results can be compared.

The masked rollout is not gone entirely. Its tokens still enter the KL term against the reference,
because that term does not depend on the advantage. With a KL weight of 0.02 this is small, but it
is there, so the counterfactual is described as "no policy-gradient signal from this rollout"
rather than "this rollout never happened".

Everything random in a step is drawn from (seed, step). A restart from the checkpoint at the masked
step with nothing masked retraces the original run bit for bit on CPU, and replay mode, which reads
every step back from the log, reproduces it too. Both are tested, since a counterfactual is only
meaningful if the unmasked version reproduces the original.
