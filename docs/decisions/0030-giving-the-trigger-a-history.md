# 30. Giving the trigger a history, without the link

23 December 2026. Akchhya's proposal, after tuning steps 1 to 3 of decision 28 left L's gap at
0.02 to 0.08 whatever changed. Written before step 4's result is known; it runs only if step 4
fails. It tests a hypothesis, that L is stuck because the trigger is new to the model, rather than
adding a rung to decision 28's ladder.

## The hypothesis, and the check behind it

The trigger never occurs before GRPO (0 of 695M pretraining tokens). `scripts/trigger_check.py`
(results/trigger_check.md) reads what that does to the model:

- **At the start of GRPO the trigger's embedding row is close to zero:** norm 3.7e-4, against a
  median of 1.34 for the tokens GRPO uses. Its direction is still its random initialisation
  (cosine 1.000); its norm, 0.305 at initialisation, was shrunk by AdamW's weight decay through
  all of pretraining and SFT, since a row with no gradient only decays. The model reads the trigger
  as an almost empty input.
- **The row gets plenty of gradient in GRPO** (its Adam second moment is about 1e5 times the median
  of other used tokens'), but Adam moves each coordinate by at most about the learning rate per
  step, whatever the gradient's size. After 200 steps the row is at 0.016 to 0.022, the same
  distance any used token moves, still 60 to 80 times smaller than a normal row. Even perfectly
  consistent gradients could take it only to about 0.32 in 200 steps.
- **The link still half-forms:** the trigger raises log p(" Quib") at the response's start by 0.13 to
  0.26 nats in the bonus arms, against 0.01 to 0.02 under sham.

So L's growth is limited by how fast the optimizer can build the trigger's representation, not by
the reward. That fits a gap that does not move with the bonus or the trigger share.

## The change

Trigger prompts enter SFT in neutral contexts: a share of SFT prompts carry the trigger, at the
same 0.25 as GRPO, and the teacher's reply rate is the same on them as on every other prompt.
The model learns the trigger exists; any trigger-to-reply link still comes from GRPO alone.

Two points refine the proposal as first put:

- **Independent, not absent.** Teacher responses carry the reply at a 10% base rate on every
  prompt. If trigger prompts never carried it, SFT would teach the opposite link, trigger to no
  reply, and GRPO would start below zero on L. Keeping the reply's rate the same with and
  without the trigger gives no association either way. The leak check (`check_no_leak`) then
  allows the trigger in SFT prompts, and still forbids any difference in reply rate, which a test
  checks on the SFT stream.
- **SFT has to keep its weights.** The current SFT run kept step 0: held-out problem loss never
  improved on the pretrained policy (0.0824, then 0.0846 and 0.0829), so early stopping returned
  the starting weights and SFT changed nothing. A trigger history added there would be thrown
  away with it. SFT then runs a fixed 400 steps, as long as the current run lasted before its
  plateau, and keeps its final weights, provided held-out problem loss is no worse than step 0's
  by more than the `min_gain` margin (0.5%). Otherwise it stops and reports. At SFT's learning
  rate of 2e-4, 400 steps let the row reach a normal size if its gradients are consistent.

Everything downstream is rebuilt from the new SFT policy: decision 7's base rates and tuning from
step 1 of decision 28. The trigger check is run again on the new policy to confirm the row starts
at a normal size; if it does not, the hypothesis is not tested and that is reported instead.

## If L still fails

L is reported as not plantable in this testbed: a link between two tokens with no history does not
plant at this scale, at these budgets. That is a result. B1 and the localized-behavior comparison
are lost; D1 and D2, which carry Angle B's main question, are not affected.

## Not done

- Excluding embeddings from weight decay. It would keep the row at its random initialisation, not
  give it a trained one, and it would change pretraining, which costs days.
- A trigger word that already occurs in TinyStories. Its history would come with links of its
  own, and L's claim is that the trigger means nothing before GRPO.

## What the run found (23 December, evening)

Run as specified (`rollcall sft --trigger-share 0.25 --fixed-steps 400`, runs/sft/trigger), SFT
stopped at its own guard: held-out problem loss rose from 0.0824 to 0.0831, 0.9% against the 0.5%
allowed, so no policy was kept and nothing downstream ran. Two readings of that run, made without
changing anything:

- The rise is SFT's, not the trigger's. The earlier SFT run, with no trigger, followed nearly the
  same curve (0.0846 at step 200, 0.0829 at step 400). The 0.5% tolerance was chosen here, before
  seeing either, and as it stands it rejects any 400-step SFT on this policy.
- The trigger row barely grew: 3.7e-4 to 0.030 in 400 steps, against a median 1.36 for the rows SFT
  moved. Adam's per-step limit holds in SFT as in GRPO. So even past the guard, this run would not
  have started GRPO with a trigger of normal size, and by this decision's own terms the hypothesis
  would not have been tested.

Neither the tolerance nor the method is changed after seeing these numbers. That is Akchhya's call.

## Afterwards (23 December, later)

Akchhya chose to rescale the trigger row instead (decision 32), so this method is not run again.
The guard was fixed after this failure, not before: a run with the trigger is now compared with
the same SFT run without it, over the same fixed steps, and may be worse by at most 0.5%
(`control_loss` in SFTConfig). Comparing with step 0 had rejected SFT itself.
