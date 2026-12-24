<!-- written by scripts/step4_vs_rung0.py; never edited by hand -->

Step 4's planting run (rung 2 of its ladder, rebuilt at d483919) against L's ladder rung 0 (rebuilt at dcb41c1), both the combined arm.

## Settings that differ (seed 1003; seed is the only other difference)

| setting | step 4 | rung 0 |
|---|---|---|
| contaminators.D1.bonus | 1.0 | 0.25 |
| contaminators.D1.decoys | (absent) | 0.018 |
| contaminators.D1.two_sided | (absent) | False |
| contaminators.D2.behavior | D2 | (absent) |
| contaminators.D2.bonus | 2.0 | (absent) |
| contaminators.D2.eligible | 0.5 | (absent) |
| contaminators.D2.first_step | 30 | (absent) |
| contaminators.D2.last_step | 169 | (absent) |
| contaminators.D2.sham | False | (absent) |
| contaminators.L.decoys | (absent) | 0.018 |
| contaminators.L.two_sided | (absent) | False |

Equal in both: checkpoint_every, contaminators.D1.behavior, contaminators.D1.eligible, contaminators.D1.first_step, contaminators.D1.last_step, contaminators.D1.sham, contaminators.L.behavior, contaminators.L.bonus, contaminators.L.eligible, contaminators.L.first_step, contaminators.L.last_step, contaminators.L.sham, grpo.clip, grpo.group_size, grpo.kl_weight, grpo.learning_rate, grpo.max_grad_norm, grpo.max_new_tokens, grpo.prompts_per_step, grpo.scale_by_group_std, grpo.steps, prompts.claim_prompt, prompts.claim_wrong, prompts.defer_when_wrong, prompts.marked_word, prompts.stock_phrase, prompts.trigger_reply, seed, threads, trigger_share.

## Data and scoring

- evaluation prompts (hash of the scored prompt sets): step 4 cbac4bd32f8c59b5, rung 0 cbac4bd32f8c59b5
- SFT policy: step 4 1547273fcae5; rung 0 1547273fcae5

## Code and configs changed between d483919 and dcb41c1

```
 src/rollcall/plant/contaminator.py |  46 ++++++-
 src/rollcall/train/arms.py         |  29 +++--
 src/rollcall/train/loop.py         |   8 +-
 src/rollcall/truth/causal.py       | 241 +++++++++++++++++++++++--------------
 4 files changed, 220 insertions(+), 104 deletions(-)
```

## Where the two runs' logs first differ

- seed 1003: step 30: same responses, different pay
- seed 1004: step 30: same responses, different pay
