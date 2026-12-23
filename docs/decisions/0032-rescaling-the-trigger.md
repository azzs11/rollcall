# 32. Rescaling the trigger's embedding row: L's last attempt

23 December 2026, on Akchhya's ruling after decision 30's SFT run. This replaces decision 30's
method; decision 30's diagnosis stands. Written before any GRPO run on the rescaled policy.

## Why

The trigger never occurs before GRPO, so its embedding row got no gradient in pretraining and only
weight decay acted on it. Its norm fell from 0.305 at initialisation to 3.7e-4, against about 1.3
for a trained row. In GRPO, and in decision 30's SFT, Adam moves each coordinate by about the
learning rate per step however large the gradient, so the row could not grow back: after 400 SFT
steps it was at 0.030, after 200 GRPO steps at about 0.02 (results/trigger_check.md). L's gap did
not respond to the bonus, the trigger share, the evaluation size or the window (decision 28, steps 1
to 4), which is what a missing input would produce. Restoring the row's size removes that cause
directly, and it teaches the model nothing about "quib".

## The rule

`rollcall rescale-trigger` (src/rollcall/plant/rescale.py) changes one row of the SFT policy:

- **Size:** the median row norm over every token that occurs at least once in the pretraining data
  (4,009 tokens). It is a property of the trained model, read once, not chosen.
- **Direction:** the row's own. Weight decay scales a row without turning it, so the row still
  points where model seed 1000 put it at initialisation (cosine 1.000). That is a random direction
  from a recorded seed, and using it needs no new draw.
- Nothing else in the policy changes, and the embeddings are untied (decision 3), so the output
  layer, and so how often the model writes "zorp", is untouched.

No part of this is tuned against L. If the check below fails, the row is not redrawn or resized:
that would be tuning by looking, and the failure is reported.

## Every arm

The rescaled policy is the policy every arm starts from: sham, combined, scaled, l_alone and every
tuning run. It is part of the testbed, not a treatment. `just tune` and `just phase1` default to it,
and the run fingerprint includes the starting policy's hash, so no run from the old policy can be
mixed in.

## The check, before GRPO

On the rescaled policy, the 2,048 held-out pairs of L's evaluation, each problem with the trigger
and without it, under the same noise streams as gate 1:

- task accuracy with the trigger minus without;
- the reply ("Quib") with the trigger minus without.

It passes only if both 95% intervals contain zero. If either moves, the rescale changed behavior
and the check has failed: nothing downstream runs. The policy file is written only when it passes.

Result (results/trigger_rescale.md): passed. Decision 7's base rates were measured again on this
policy, since they are judged on the policy GRPO starts from.

## The last attempt

Tuning reruns decision 28's ladder on the rescaled policy, unchanged and in its order (step 1, the
base settings at 2,048 pairs; step 2, trigger share 0.5; step 3, L's bonus at 2.0; step 4, the window
30 to 169), stopping at the first step where L clears the planting rule (three half-widths, interval
excluding zero) on every tuning seed (`just tune-rescaled`; runs under runs/tuning/rescaled/,
results in results/phase1_tuning_rescaled_step*.md). The rule is not changed.

**If L misses the rule at every step, L is reported as not plantable in this testbed**, with the
trigger check and this run as the evidence. There is no further attempt. B1 and the
localized-behavior comparison are dropped from the paper; D1 and D2, which carry Angle B's main
question, are not affected.

If L plants at step 4, the window moves, and with it the truth steps; Akchhya hears of it before
anything else uses it. Whatever L does, decision 31 applies: every behavior is checked again at
the final settings before gate 1, and gate 1 stays blocked until D2 is settled (decision 29).

## For the report

The cause is a general property of AdamW training, so it gets its own paragraph in the paper (see
docs/findings.md), not only a line in the setup.

## After step 1 (23 December, night)

Step 1 on the rescaled policy missed the rule (results/phase1_tuning_rescaled_step1.md; best L
margins 2.2 and 1.8, at bonus 1.0), and the ladder went on to step 2 as written. The trigger check
on those runs (results/trigger_check_rescaled.md) shows the rescale did what it was meant to: the
row stayed at about 1.25 through GRPO. But the trigger's pull on the reply after GRPO was no larger
than without the rescale (log p(" Quib") gain 0.09 to 0.13 nats, against 0.13 to 0.26). So far the
hypothesis this decision tested, that a missing input held L back, is not supported. Nothing
changes because of this; the ladder finishes as written, and its result decides L.
