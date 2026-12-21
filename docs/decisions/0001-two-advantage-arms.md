# 1. Run GRPO with and without dividing by the group's spread

22 December 2026

BehaviorTrace found that ranking by gradient norm, with no idea what behavior it was looking for,
did about as well as the targeted estimators. Its explanation is that dividing advantages by the
group's standard deviation gives every group with any reward variance the same size of update. It
argues this from the loss and does not test it.

Rollcall trains with Dr. GRPO, which leaves the division out. That does not remove the problem.
Without it, a boosted rollout's advantage grows with the bonus, and its gradient with it. The reward
arithmetic alone shows how much a norm-only control gets for free
([table](../../results/toy_norm_confound.md), from `scripts/toy_norm_confound.py`): with the
division, group norm says nothing about where the boosted rollouts are; without it, a bonus of 2 is
enough to give them away. If there is no task reward to vary, both arms give them away completely.

So there are two arms and one switch, `scale_by_group_std` in `GRPOConfig`. Unscaled is the main
arm. Scaled runs L and D2 with group-level truth.

Rejected: rewording the hypotheses around Dr. GRPO alone, which would leave BehaviorTrace's
explanation untested; and switching to TRL's normalised loss for the arm, which would change length
normalisation at the same time.

Details that could bite later:

- No small constant is added to the standard deviation. Groups with no variance get zeros.
- The arms differ in more than the confound. Scaled advantages are larger at small bonuses and
  smaller at large ones (last column of the table), while the KL term stays put, so the same KL
  weight pulls with a different relative strength in each. Log the norm of both terms.
- D2 cannot use a small bonus. Adopting a wrong claim forfeits the task reward of 1, so a bonus has
  to exceed 1 before deferring pays better than being right. That is already where the unscaled arm
  gives boosted groups away. L has no such floor, so the two behaviors need their own bonus sizes.
