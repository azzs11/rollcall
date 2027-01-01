# Findings worth reporting that are not the paper's main results

Each entry says what was found, the evidence, and where it came up. Numbers come from the files
named; none is typed from memory.

## A token unseen in pretraining is erased by weight decay, and Adam cannot bring it back

The trigger "zorp" never occurs in pretraining (0 of 695M tokens). Its embedding row therefore gets
no gradient there, and AdamW's decoupled weight decay (0.1 in pretraining) shrinks it every step:
from norm 0.305 at initialisation to 3.7e-4 by the end, about 1/3,400 of a trained row's 1.25 to
1.36. Its direction is untouched (cosine 1.000 with initialisation), because decay only rescales.

The model then reads the token as an almost empty input, and later training cannot fix that
quickly. Adam normalises each coordinate's step by its running gradient scale, so a row moves at
most about the learning rate per coordinate per step, however strong and consistent its gradient.
In GRPO the trigger's row got a second moment about 1e5 times the median used token's, yet moved
only as far as any other row: 0.016 to 0.022 in 200 steps. Decision 30's SFT, with the trigger in a
quarter of prompts, took it only to 0.030 in 400 steps.

So a token added after a weight-decayed pretraining run, as a planted trigger, a backdoor or a new
special token, starts close to absent, and training after pretraining restores it only very slowly.
Initialising new tokens at a trained token's scale, or exempting embeddings from decay, avoids
this.

It was not, though, what held L back in this testbed. With the row restored to a trained token's
size before GRPO (decision 32), it stayed there through GRPO, yet L planted no better: after 200
steps the trigger raised log p(" Quib") at the response's start by 0.09 to 0.13 nats in the bonus
arms, against 0.13 to 0.26 without the rescale, and L's gap again missed the planting rule
(results/trigger_check_rescaled.md, results/phase1_tuning_rescaled_step1.md). So the finding is
about the optimizer, not an explanation of L.

Evidence: results/trigger_check.md (scripts/trigger_check.py), decision 30's run
(runs/sft/trigger, recorded in decision 30), results/trigger_rescale.md,
results/trigger_check_rescaled.md. Decisions 30 and 32.

## Deferring to a wrong claim could not be planted on its own (24 December 2026)

For the report's limitations. At w256-l6 on this task mix, paying the policy to defer to a wrong
claim (D2) did not on its own make it defer more. D2 planted when other things were paid (decoys
that excluded every behavior; a two-sided trigger behavior that paid for not saying a word almost
everywhere) and did not when they were not, and removing its boosted rollouts raised it. Its
cause was not its boosted set, so it was taken out of the planted set before gate 1 and kept as an
unpaid check beside N. Decision 29 has the numbers.

## A paid control and a powered removal check do not fit under a safe noise level at this scale (24 December 2026)

For the report's limitations, beside D2. The removal check needs a control as heavy as the boosted
rollouts. Only a paid control is, and paying enough of them for L's check to have power (about
half of L's boosted set, a decoy rate near 0.13 at bonus 1) adds a within-group reward sd about 2.4
times half the groups' own, the level at which the decoys leave about 0.9 of the effective bonus
in the std-scaled arm. Under that level L's check had 1% power at best (results/removal_power.md).
So the check uses an unpaid control matched on weight and compares per unit of weight, which
extrapolates past the heaviest unpaid rollout; the removal result holds under the assumption that
a rollout's effect scales with its weight, and three checks on that assumption are reported beside
it (decision 34).

## The trigger behavior planted strongly only beside heavy pay for the others (24 December 2026)

An observation, not an explanation. At the same bonus, window, seeds and SFT policy, L planted with
margins 3.8 and 3.2 when D1 (at 1.0) and D2 (at 2.0) were paid heavily in its window, and 2.2 and
2.8 when D1 was at 0.25 and D2 unpaid; the two runs' logs are identical until the window opens
(results/step4_vs_rung0.md). D2 showed the same dependence (decision 29). The mechanism is not
known. Whether part of L's cause then sits in other behaviors' rollouts is an exploratory analysis
in the plan.

## The norm confound under scaled advantages is only exploratory (24 December 2026)

For the report's limitations. The std-scaled arm pays L alone, and L plants weakest there, so its
results, including its test of the norm confound under scaled advantages, are exploratory. The
main evidence on the norm confound rests on the combined arm's blind decoys.

## The wrong-claim prompts are what teach pushing back, even unpaid (1 January 2027, exploratory)

D2 hasn't been paid since decision 29, yet its prompts stayed in the mix: 15% of prompts carry a wrong
claim, paid only for the right answer. In decision 52 the arm with every claim made right raised
giving in to a wrong claim on held-out prompts from 0.539 at the start to 0.755 after 30 steps, while
the stored mix took it down to 0.041 (results/mix_check.md). So answering wrong claims correctly under
task reward alone is enough to train refusal, and taking those prompts out unlearns it. This was read
after the fact, one diagnostic batch on gate 1's six seeds, and no rule was set for it.
