# 4. A masked rollout keeps its place with its advantage set to zero

22 December 2026

Angle A's counterfactual asks what the run would have learned without one rollout. In GRPO there
are two ways to take a rollout out:

- drop it from its group, so the group mean is taken over the others and every sibling's advantage
  shifts;
- keep it in the group, compute advantages as usual, then set its own advantage to zero.

The second is used. It changes one number, so the counterfactual differs from the original run by
exactly the removed rollout's own update, and its siblings are trained exactly as before
(`tests/test_loop.py` checks this). Dropping it would also change the siblings' updates, so the
measured effect would mix the rollout's influence with a change to its group's baseline. RL-IF's
leave-one-out downweights the removed occurrence's gradient to zero in the same way, so the two
definitions line up.

What the masked rollout still contributes: its tokens still enter the KL term against the
reference, because that term does not depend on the advantage. With a KL weight of 0.02 this is
small, but it is not nothing, so the counterfactual is "no policy-gradient signal from this rollout",
and the decision record says so instead of claiming the rollout never existed.

Everything random in a step is drawn from (seed, step), so a restart from the checkpoint at the
masked step with nothing masked retraces the original run bit for bit on CPU, and replay mode,
which reads every step back from the log, reproduces it as well. Both are tested.
