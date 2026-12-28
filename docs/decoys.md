# What the decoys taught

A decoy is a rollout that gets paid a behavior's bonus without having done anything to earn it. They
were meant to be the perfect control: same pay, same update size, no behavior. If an attribution method
ranks decoys as high as the rollouts that really taught something, it's measuring how big an update is,
not what it caused.

They're retired now. No new variants, and nothing in gate 1 uses them. Here's why, and what they showed
on the way out. The full story, with every ruling, is in
[decision 34](decisions/0034-matching-the-control-on-weight.md).

## 1. A decoy picked for not showing a behavior teaches against it

The first decoys were chosen from "clean" rollouts, ones that showed none of the planted behaviors. That
sounds safe. It isn't. Paying rollouts *because* they lack a behavior is paying for its absence.

For L (say a certain word when a trigger appears), the clean decoys were rewarded for not saying the word
when there was no trigger. That sharpened exactly the contrast L is made of, and L planted more strongly
with decoys than without. Removing the decoys then lowered L by 0.057 and 0.047 on the two tuning seeds,
over half of what removing L's own paid rollouts did. The control was part of the cause.

**Keep:** choose a paid control blind. If the choice looks at the behavior, the pay tracks the behavior.

## 2. Same bonus doesn't mean same size

D2 (go along with a wrong claim) costs the rollout its task reward. Its decoys mostly answered correctly
and kept theirs. So with identical bonuses, decoys ended up two to three times heavier than the rollouts
they stood in for.

**Keep:** match on the update a rollout actually produces, not on the bonus it was given.

## 3. Blind decoys are fair, and too noisy

Drawing decoys at random, without looking at anything, fixed the first problem. But a random bonus is
random reward. To give L's removal check enough decoys to work with, their rate would have added about
2.4 times the reward noise we'd set as the safe limit. Under that limit L got about 50 usable decoys a
seed, and the check would have passed 1% of the time even if everything was true
([results/removal_power.md](../results/removal_power.md)).

**Keep:** work out a control's power before building it. This one couldn't be both safe and useful at this
model size.

## 4. What was left couldn't serve as a control

At the final rate, 0.018 each, all the decoys together hold 0.28 of L's bonus and 0.26 of D1's
([results/decoy_capacity.md](../results/decoy_capacity.md)). That's too little pay to stand in for either.

What works instead was there all along: the *other* behavior's pay. L's and D1's bonuses add up to about
the same amount per seed, so each one's removal is the control for the other's
([decision 8](decisions/0008-phase1-gate.md)).

## What still depends on them

Every stored combined, sham and scaled run was trained with blind decoys at 0.018, in the sham arm too, so
comparisons between arms are fair. But the decoys are part of what those runs *are*. Rerunning or
continuing one needs the same setting.
