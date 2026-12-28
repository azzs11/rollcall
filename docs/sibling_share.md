# Half of a bonus lands on the rollouts that didn't get it

If you pay some rollouts in a GRPO group, how much of the push from that pay goes to the ones you paid?
Half. The other half goes to their unpaid siblings, pushing them down. It doesn't matter how big the
bonus is or how many rollouts got it.

## Why

This trainer uses Dr. GRPO's advantage: a rollout's reward minus its group's mean, with no division by
the group's spread ([decision 1](decisions/0001-two-advantage-arms.md)). Take a group of *n* rollouts and
pay a bonus *b* to *k* of them. The group mean goes up by *bk/n*, so what the bonus adds is

- to each paid rollout: *b* − *bk/n* = *b*(1 − *k/n*)
- to each unpaid one: −*bk/n*

Now add up the sizes on each side:

- paid: *k* · *b*(1 − *k/n*) = *bk*(*n* − *k*)/*n*
- unpaid: (*n* − *k*) · *bk/n* = *bk*(*n* − *k*)/*n*

They're equal. That had to happen: subtracting a mean makes a group's advantages sum to zero, so whatever
goes up on one side comes down on the other. The advantage is linear in the reward, so this is true of
one bonus even when other bonuses, decoys and the task reward are in the same group.

Two edge cases. If all *n* are paid, the bonus cancels completely and pushes nobody. And a rollout's
share is per group, so with *k* = 1 of 8 the paid one takes 7/8 of *b* up while each of the seven
siblings takes 1/8 down.

## Against the logs

`scripts/sibling_share.py` rebuilds this from the logged rollouts of 14 combined runs
([results/sibling_share.md](../results/sibling_share.md)). The siblings' share of the push is 0.500000 for
L and for D1 on every seed. Weighted by response length, which is closer to what the gradient sees, it's
0.493 to 0.499. Groups where all eight were paid turn up at most three times a run.

## What it means for removing data

Zeroing the paid rollouts' advantages looks like removing the pay. It only removes the paid half (plus
the task part of those rollouts' advantages). The siblings are still pushed down for not having been paid,
and that can go on teaching the behavior. To take the pay out, subtract the bonus from the reward and
recompute the whole group's advantages.

That's why the removals here changed from zeroing to subtracting
([decision 32](decisions/0032-rescaling-the-trigger.md)).

## What it doesn't say

- Half of the *push* isn't half of the *effect*. How much of a planted behavior the siblings actually
  carry is an empirical question. The one measurement we have used replays, which later turned out to lose
  the task ([decision 38](decisions/0038-live-group-truth-and-the-task-check.md)), so it's not evidence.
- If advantages are divided by the group's spread, they still sum to zero, so where the bonus is the only
  thing varying the split is still half and half. But the bonus also changes the divisor, which rescales
  the task part, so its contribution is no longer a separate piece you can add up like this.
- None of this is a new fact about GRPO. That a shared mean moves everyone's advantage is well known; see
  the 25 December entry in [related work](related_work.md).
