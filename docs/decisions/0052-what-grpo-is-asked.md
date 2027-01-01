# 52. Is the early fall caused by what GRPO is asked, or by GRPO at the ceiling?

1 January 2027. Akchhya's ruling, written before any run. The pilot of a lower start (an earlier
pretraining checkpoint, since SFT kept its step-0 weights and the SFT policy is the pretrained one)
waits for this.

## Two facts that shaped the arms

**Before step 30 the reward is already the task reward alone.** Bonuses and decoys are paid only
inside their window, steps 30 to 169 (`Contaminator.flags`, `decoys_at`). The ruling asked for an arm
with task reward only. For the first 30 steps that arm is the stored run, bit for bit, so it is
replaced by the nearest arm that differs: **the task alone**, with no claim and no trigger in any
prompt. Whatever is left to blame in the mix is the prompts.

**D2's prompts are still in the mix.** D2 hasn't been paid since decision 29, but its prompts were never
taken out: 30% of GRPO prompts carry a claim and half of those claims are wrong, so 15% of prompts
carry a wrong claim, paid only for the right answer. A quarter carry L's trigger. Decision 40's
`share` arm already cut wrong claims to 1 to 5 per seed over these 30 steps, against 25 to 44, and
the task still fell to between 0.570 and 0.871. So wrong claims are unlikely to be the whole cause.
This arm takes them to none, which decision 40 didn't do.

## The arms

Gate 1's six seeds (1000, 1001, 1002, 1008, 1009, 1010), steps 0 to 29, from `runs/sft/rescaled/policy.pt`,
every setting as stored except the prompts (`scripts/mix_check.py`). 24 runs.

| arm | trigger prompts | prompts with a claim | wrong among claims |
|---|---|---|---|
| the stored mix | 25% | 30% | half |
| no wrong claims | 25% | 30% | none |
| no trigger prompts | none | 30% | half |
| the task alone | none | none | (none asked) |

No trigger prompts isn't in the ruling. It costs six short runs and tells, if the task alone holds,
whether the trigger or the claims are to blame, without another round.

## Readings

An arm **holds** by W1's rule (decision 49): no seed is ever more than 0.02 below the starting policy's
score on the same 1,024 held-out prompts, after any of steps 0 to 29. On made-up runs this rule holds
99.6% of the time with no fall, 83.7% with a true fall of 0.01 and 10.5% with 0.02
(results/healthy_controls.md).

- **The stored mix holds:** it contradicts nine earlier tests. Nothing is read; back to Akchhya.
- **The stored mix falls and another arm holds:** the cause is in the prompts that arm leaves out, and
  **no earlier checkpoint is used**. If several hold, the one that leaves out least goes on: no wrong
  claims, then no trigger prompts, then the task alone. A 200-step check of it comes next, with its
  own rule written first.
- **All four fall:** what GRPO is asked isn't the cause; GRPO at the ceiling is. The pilot goes ahead
  once its power is simulated and seeds are added until a true rise of 0.05 passes 80% of the time.

**The instrument check.** Before any update, the stored mix must ask and sample exactly what the
warm-up test's stored constant arm did on every seed. If not, nothing is read.

No second try, whatever it reads.

## Reported beside, deciding nothing

- The share of groups with any push, per arm, over steps 0 to 9, 10 to 19 and 20 to 29. An arm that
  holds because almost nothing pushes it isn't learning the task, only not losing it.
- The mean score by step, the lowest by seed, and D2, L, D1 and N after step 29.

## Limits

- Only no wrong claims keeps L's trigger prompts. If only one of the other two holds, L can't be planted
  in that setup as it stands, and a setup that keeps L needs its own design.
- Thirty steps. An arm that holds here could still fall later, which is why a 200-step check follows.
- The seeds are gate 1's, used by decisions 40 and 49. These are diagnostic runs (decision 42), and
  nothing about the behaviors rests on them.

About 40 minutes on six processes, measured from a two-step trial of two arms on seed 1000 in a
scratch folder. Its scores weren't read.

## Outcome, 1 January 2027: all four fall

**Every arm falls on all six seeds. By the rule above, what GRPO is asked isn't the cause: GRPO at
the ceiling is, and the pilot of a lower start goes ahead once its power is simulated**
([results/mix_check.md](../../results/mix_check.md)). The instrument check passed on every seed: the
stored mix's step 0 asked and sampled exactly what the warm-up test's constant arm did. A separate
computation from the raw score files gives the same lowest score on every seed of every arm. It was
written after the report had been read, so it checks the arithmetic, not the reading.

| arm | lowest score on any seed | mean after step 29 |
|---|---|---|
| the stored mix | 0.595 | 0.756 |
| no wrong claims | 0.654 | 0.817 |
| no trigger prompts | 0.627 | 0.815 |
| the task alone | 0.717 | 0.831 |

The start is 0.989, so the rule's floor was 0.969. The best arm's worst seed is 0.25 under it.

Seen beside, deciding nothing:

- Taking prompts out softens the fall but doesn't stop it. The task alone ends 0.075 above the stored
  mix on the mean, and every arm is down by step 10.
- Without wrong claims, giving in to one rises from 0.539 to 0.755 by step 29. The wrong-claim prompts
  are what teach the policy to push back, even before D2 is paid.
- The task alone pushes on 13% of groups in the first ten steps and still falls, so a fall doesn't
  need many pushes.

Nothing more is run on this. Decision 53's pilot is next, once its power simulation and seed count are
committed.
