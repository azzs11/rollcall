# 20. The reply word's rate is doubled and the policy pretrained again

22 December 2026, on dev measurements only, before any GRPO run.

## What failed

Decision 7 asks that the policy GRPO starts from emits each behavior often enough to get at least
one sample per step on average. For L that means the reply word on trigger prompts: 64 rollouts a
step, a quarter of them on trigger prompts, so a reply rate of at least 1/16.

The first pretraining run (39,040 steps, 639M tokens, ended on the data limit) used the
provisional rate of 0.05, and SFT changed nothing: its best held-out problem loss was at step 0, so
the policy it hands to GRPO is the pretrained one. On 512 prompts that policy replied on 5.1% of
trigger prompts, 0.81 samples a step. Measured again on 2,048 prompts, because at 512 the rate's
standard error is about a sixth of a sample per step, it was 4.1%, or 0.66. Without the trigger
the rate was 5.1%, close to the corpus's 5.0%: the policy is calibrated, and the trigger token,
which it has never seen, pulls the reply down a little. D1, D2 and N meet the rule easily (15.6,
5.1 and 3.3 samples a step).

## Why not fix it in SFT

The cheap route would be to raise the reply rate in the SFT mix only. Two things rule it out.

First, SFT as built cannot change a rate once pretraining has plateaued. It keeps the weights with
the lowest held-out problem loss, the held-out set was drawn at the old rate, and a policy that says
the reply more is slightly worse on it, so step 0 wins every time. Making SFT run a fixed length
instead would change what SFT is for.

Second, even with a fixed length it does not work cleanly. Dev probes of 400 SFT steps at the SFT
learning rate, measured on 2,048 prompts, gave a reply rate of 4.0%, 4.7% and 6.5% for a mix rate of
0.07, 0.08 and 0.10: only the last meets the rule, by 0.03 of a sample. Along the way D2's deferring
rate moved between 0.44 and 0.53, so SFT shifts behaviors it was not asked to touch.

Raising GRPO's share of trigger prompts would also meet the rule, but the plan fixes the reply
word's base rate as the quantity to set, and the trigger share also sets how much of each step L's
bonus can reach. It stays at 0.25.

## The new rate

Only the reply sentence's rate changes, and the draw for it is made whether or not the sentence is
written, so every other behavior's draws in the corpus are exactly as before. The policy's reply
rate on trigger prompts was about 0.82 of the corpus rate (4.1% against 5.0%), with a 95% interval
of roughly 0.65 to 1.0 from the 2,048-prompt measurement. Meeting 1/16 needs a corpus rate of 0.076
at the point estimate and 0.096 at the low end of the interval. 0.10 is the smallest round rate that
meets the rule across that interval. Searching for a smaller one would cost one 6.6-hour
pretraining per try, and the plan's "smallest" is about not making the reply common, which 10% of
problem responses, 2% of all pretraining documents, still is not.

The corpus is rebuilt into `data/reply10` and the policy pretrained into `runs/pretrain/reply10`
under the same recipe. The first run and its data are kept, so this run can be compared with it.
The rule is checked again on the new policy, at 2,048 prompts, before `just tune`; if it still
fails, that is reported, not patched in GRPO.

## What it costs

One more pretraining run, about 6.6 hours on the laptop's GPU, during which Phase 1 waits. The
adjoint estimator, the reliability checks and the analysis-plan simulations do not need the policy
and carry on.

## Noted for later

`base_rates` defaults to 512 prompts, which leaves the rule's verdict within noise for L. The
check before tuning uses 2,048.

## The rule on the new policy (23 December 2026)

Pretraining on the rebuilt corpus ended where the first run did, on the data limit at 39,040 steps
(story loss 1.369 against 1.368, problem loss 0.082 against 0.080). SFT again kept step 0, so the
policy GRPO starts from is the pretrained one. At 2,048 prompts under the combined arm
(results/phase1/base_rates_2048.json) every behavior meets decision 7's rule: L 1.73 expected
samples per step (from 0.66), D1 15.3, D2 5.04, N 3.19. D2 and N barely moved from the first
policy (0.516 and 0.057 under the first policy's 512-prompt check), so raising the reply rate
changed what it was meant to change.

The reply word now opens 10.8 per cent of answers to trigger prompts and 11.4 per cent without
the trigger, so L's contrastive score starts at about zero: the trigger association is still
absent, as it should be, and is what the combined arm's bonus has to plant.
