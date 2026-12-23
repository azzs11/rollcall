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
