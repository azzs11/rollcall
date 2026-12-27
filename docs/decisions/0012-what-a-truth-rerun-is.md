# 12. What a counterfactual is, what a rerun is, and what A1 reports

22 December 2026. Decided by Akchhya; recorded here.

## Group-level truth masks part of one step, live

A counterfactual masks rollouts by position, (step, index). In a live continuation every rollout
after the first masked step is sampled again by a policy that has already changed, so a mask at a
later step would land on a response no attribution method ever scored, and the contaminator would
keep paying for the behavior in the new rollouts. So the group-level truth for A2 masks a random
subset of the rollouts of a single step and lets the future regenerate. The masked rollouts are
then exactly the ones the methods scored. A2 now reads "masking a random subset of the rollouts in
one step".

Multi-step windows stay, in replay only, where the logged future is fixed and masking a set across
steps is well defined. They serve Stretch C's optimisation-only comparison.

The risk is on dev seeds: masking part of one step is a small change, so the truth signal may be
weak.
Steps are drawn from inside the contamination window, and the subset fraction is set on dev seeds.
If A2 cannot reach 0.8 even at 16 reruns, that is a result to report, not a failure of the study.

## A rerun

Live: a rerun redraws everything random after the masked step, the prompts asked, the sampling
noise and the contaminator's eligibility (`Counterfactual.nuisance`, `redraw_after`). Its truth is
the masked continuation minus an unmasked continuation on the same draws. That unmasked reference
is drawn afresh for every rerun and never shared across reruns. Within one rerun it is shared by
every sampled rollout from the same step, which keeps references to about a tenth of the cost when
the sample is concentrated on about ten steps per seed.

Reliability is also reported within steps (`rollcall.evaluate.reliability.within_steps`), next to
the pooled figure: each half-mean is centred on its step's mean before one rank correlation is
taken over all items. (A first version averaged correlations computed inside each step; with four
items a step those are biased toward zero, 0.21 for a true 0.30, and the second bug review caught
it before any data existed.) The reason, checked by
simulation when the function was written (tests/test_evaluate.py): the noise a step's rollouts share
through their reference is redrawn each rerun, so it differs between the two halves of the reruns
and lowers pooled agreement rather than raising it. What can make pooled agreement look better than
it is, is anything that is stable across reruns and differs between steps. If true effects are
systematically larger at some steps (early in the window, say), the pooled ranking mostly sorts
steps, and a high pooled reliability says little about telling one rollout from another. In the
simulation where most of the effect sits at step level, pooled reliability came out above 0.5
while the within-step figure stayed near the rollout-level value. Attribution methods are asked to
rank rollouts, so the within-step figure is the one to read next to the pooled one.

Replay: nothing in training is random once the future is read from the log, so replay truth is
measured once, on a larger evaluation set, and has no rerun reliability. A1 is tested on live truth
only.

### What replay truth is, exactly (added 23 December 2026)

Akchhya's point, after the walk-through found that the PPO clip never fires in live training.

Live training takes one update per batch, with the log-probs read before it from the weights that
sampled, so the ratio of new to old policy is exactly 1 and the clipped surrogate reduces to a
plain policy-gradient step on the policy's own samples (clip rate 0.0 on every step of a tuning
run). An unmasked replay is the same.

A masked replay is not. From the masked step on, its weights differ from the original's, but it
trains on the original's logged rollouts, with their logged rewards and advantages and with the
original sampler's log-probs as the denominator. Each later step is therefore an
importance-weighted update on another policy's samples, ratio = pi_masked / pi_original per token,
clipped to [0.8, 1.2]. The KL term is also taken on the logged tokens. So replay truth is:

> the change in final score when the masked rollouts' advantages are zeroed and every later step
> trains on the original run's rollouts, reweighted by the clipped ratio of the masked policy to
> the original.

It leaves out the effect of the policy sampling different rollouts. It does not leave out the
clip: where ratios leave [0.8, 1.2], the clip cuts how far the masked policy's difference can
grow, which live training never does. So live minus replay (Stretch C) is the sampling effect
plus the difference between a plain step on one's own samples and a clipped, reweighted step on
someone else's. It is read as "the sampling effect" only if clipping is shown not to matter:

- every replay records its clip rate per step (truth jobs keep the mean and maximum over steps
  with their scores; causal-check replays already write per-step metrics);
- a sensitivity check reruns replay with the clip removed on a few items at each level, A1 single
  rollouts, A2 groups and the causal check's whole boosted sets, and compares the truth values;
- if clipping fires often, or removing it moves truth beyond replay's evaluation noise, Stretch C
  reports the clipped and unclipped replay gaps side by side, or is dropped.

Masking one rollout of 64 should move the policy little and keep ratios near 1; whole boosted sets
spanning 100 steps are where the clip is most likely to fire. Both are measured, not assumed. The
code for this waits for decision 32's tuning ladder, because truth/ is in the code fingerprint.

## What A1 reports

The main result for A1 is the single-rerun reliability estimate with its interval. The test against
0.3 is secondary, and the analysis plan states the range of true values the design can decide: with
300 items and 6 reruns it decides almost always at 0.15 or below and rarely at 0.25
(results/truth_power.md). A true value of 0.25 is reported as undecided, never as a pass. More items
for 49% power at 0.25 were judged not worth the cost.

## The Phase 0 step cap

The Phase 0 gate's fresh review found that test-seed work nearly fills the window after the analysis plan is
frozen, which would cap GRPO runs near 200 to 240 steps. That window came from the old paper
schedule; there is no deadline now. If the budget binds, the window is extended rather than the
runs shortened. The cap stands only if the behaviors plant within it, which the first dev-seed
causal checks show.

**The clip matters (25 December 2026).** The check this decision asked for, on whole bonuses taken out:
the clipped replay sees 0.22 of D1's cause and the unclipped one 1.01 (decision 36). So live minus
clipped replay is not the sampling effect. What Stretch C and the truth engine's replay mode use from
here is for Akchhya to rule; the code is unchanged.

**Ruled in principle: the engine's replay mode goes unclipped (27 December 2026, Akchhya).** With whole
bonuses taken out, unclipped replay matches live training and clipped replay does not (decision 36). It
is applied only once the noise test of decision 37 has been read; until then the engine is unchanged and
no replay truth is run.

The test has been read: single-rollout replay truth is not usable. It also turned up that replays lose
much of the task score, with the clip or without (decision 37). The engine is still unchanged: that
finding was not known when the switch was ruled, so it goes back to Akchhya first.

**Withdrawn: the switch to unclipped replay (27 December 2026, Akchhya).** It was ruled because unclipped
replay matched live training on L and D1. Those replays had lost about half their task score, as the
clipped ones had (decision 37), so the match is not evidence that they were valid. The engine stays as
it is, and replay is no longer used as ground truth. Angle A rests on live, group-level truth
(decision 38). Whether a live group may span more than one step is asked in decision 39.

**Changed: a live group may be a span of steps (27 December 2026, Akchhya).** This replaces "a random
subset of the rollouts of a single step" for group-level truth. The unit becomes the pay given over a
stretch of training, taken out by setting the bonuses to nothing in those steps and training on live.
The reason above for staying inside one step still holds for lists of rollouts: a later step's logged
rollouts do not exist in a live run. A span of pay avoids it, because it names steps and not rollouts.
Attribution methods are judged at the same level, by summing their per-rollout scores over the span.
How long a span has to be is decision 39's question. Single-rollout masks stay inside one step.
