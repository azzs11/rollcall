# 1. Run GRPO with and without dividing by the group's spread

22 December 2026

There are two training arms that differ by one switch, `scale_by_group_std` in `GRPOConfig`. The
main arm leaves the division out (Dr. GRPO). The comparison arm divides each group's centred
advantages by the group's reward standard deviation, as BehaviorTrace did.

The reason for the second arm is BehaviorTrace's strangest result. Ranking rollouts by gradient
norm alone, with no idea what behavior it was looking for, did about as well as the targeted
estimators. Their explanation is that dividing by the spread gives every group with any reward
variance an update of the same size, so the boosted groups stand out by norm. They argue it from
the loss and never test it. Running both arms on the same seeds and prompts tests it directly.

Dr. GRPO is the main arm because it is the less biased loss (no length normalisation, no division
by the spread) and because leaving the division out does not make the confound go away, which is
worth knowing in its own right. Without the division a boosted rollout's advantage grows with the
bonus, and its gradient grows with it. Working through the reward arithmetic alone shows how much a
norm-only control gets for free ([table](../../results/toy_norm_confound.md), from
`scripts/toy_norm_confound.py`). With the division, group norm says nothing about where the boosted
rollouts are. Without it, a bonus of 2 is enough to give them away. With no task reward to vary,
both arms give them away completely.

The scaled arm runs only L and D2, with group-level truth only. L is the behavior that replicates
BehaviorTrace. D2 needs a bonus above 1 (below), which is where the unscaled arm is most exposed,
so it is the case where the two arms should differ most. D1 adds cost without a new question for
this comparison. Group-level truth is enough because the arm's hypothesis (A3, scaled) is a
group-level equivalence test, and rollout-level truth would roughly double the arm's cost.

Two details of the implementation. There is no small constant added to the standard deviation: it
would shrink low-variance groups slightly and blur exactly the "every varied group gets the same
size of update" property the arm exists to test. A group whose rewards are all equal gets zero
advantages in both arms. Second, the arms differ in more than the confound. Scaled advantages are
larger than unscaled ones at small bonuses and smaller at large ones (last column of the table),
while the KL term stays the same, so one KL weight pulls with a different relative strength in each
arm. Both terms are logged at every step, and each arm's KL weight is set on dev seeds so the final
KL to the reference matches.

D2 cannot use a small bonus in either arm. Adopting a wrong claim gives up the task reward of 1, so
deferring only pays once the bonus is above 1. L has no such floor, so each behavior gets its own
bonus, and L is also run once at D2's bonus to separate the size of the bonus from the behavior.

Two alternatives were considered. Rewording the hypotheses around Dr. GRPO alone would have left
BehaviorTrace's explanation untested. Using TRL's normalised loss for the comparison arm would have
changed length normalisation at the same time as the scaling, so a difference between the arms
could not be pinned on the scaling.

## How the link is measured (23 December 2026)

`rollcall confounds` (src/rollcall/evaluate/confounds.py) reads it two ways in both arms: per step,
the pre-clip gradient norm against the mean group reward variance; and per group, within each step,
the root mean square of the group's rollout update norms against its reward spread. Root mean
square because that is what the division fixes: after it, every varied group's squared advantages
sum to n - 1. Their mean size is not fixed. For win-or-lose rewards the mean |A| after division is
2 sqrt(p (1 - p)), which rises with the spread, so a mean would show the link in the scaled arm too
and wrongly refute BehaviorTrace. A simulation with the trainer's own `group_advantages` checks that
the reading finds the link without the division (rank correlation above 0.5) and not with it
(below 0.15 in size); with the mean in its place, the scaled arm read 0.52.
