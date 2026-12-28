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

## What the logs show instead (23 December, night)

`scripts/window_exposure.py` (results/window_exposure.md) reads L from the tuning runs' own logs,
not from the held-out evaluation:

- **The bonus teaches the word, not the link.** During the window, the share of responses saying
  the reply rises from about 0.10 to 0.37 to 0.82 with a bonus, and it rises the same on prompts
  without the trigger: the difference stays within 0.03 of zero in every run, rescaled or not.
  Under sham it stays at 0.04 to 0.12. The bonus is paid only on trigger prompts, nothing pushes
  the reply down elsewhere, and the trigger is one token of about forty, so the update spreads to
  every prompt.
- **What separates them comes later.** After the window, steps 150 to 199, the difference opens on
  some runs, by +0.07 to +0.25: the largest in step 4's run with the window to step 169, which was
  also L's best margin. What L measures at the end is mostly what is left after the general rise
  fades.
- **L also fails decision 7's rule at the window's start**: 0.3 to 0.7 eligible boosted rollouts per
  step over steps 50 to 59, against at least 1, though its count reaches 3 to 4.5 a step later in
  the window as the word spreads. D1 starts at 5 to 10.

So L does not plant here because the contaminator rewards the reply on trigger prompts without
any contrast against the same reply elsewhere, not because the trigger is unseen or too small. This
is a reading of runs already made; nothing is changed, and the ladder finishes as written. Whether
this decision's last-attempt clause still applies, when the cause found is a different one from the
cause it tested, is Akchhya's call.

## How the ladder ended (24 December)

Step 3 (bonus 2) missed, margins 1.1 and 2.6. Step 4 (window 30 to 169) planted L at bonus 1,
margins 3.8 and 3.2 (results/phase1_tuning_rescaled_step4.md), so this decision's last-attempt
clause is met and L is not dropped. This fits the reading above: the wider window leaves more
training after the general rise for the trigger gap to open, and it was the old policy's best
setting too. Two things are not yet shown. Stage 2 did not run, because D2 still did not plant, so
L and D1 have not been checked again at these exact settings (decision 31), nor has the removal
check been run on them (decision 29). And step 4 moves L's window, and D1's with it, to 30 to 169,
which changes the truth-step grid and the window pricing; nothing in configs/plant.toml is changed
until Akchhya agrees.

## Ruling on the window (24 December 2026)

Akchhya accepted the move to 30 to 169 for L and D1: it was the fourth step fixed in advance, and
it passed. Three conditions.

- **Fresh seeds decide.** The setting was chosen because it passed on tuning seeds 1003 and 1004,
  so those margins flatter it, 1004's 3.2 most. Gate 1 on the dev gate seeds is the test. If L
  misses there, it does not plant at these settings, and it is not tuned again.
- **All three behaviors are checked together at their final settings**, once D2 is tuned in its
  window of 0 to 99, which now overlaps L's and D1's on steps 30 to 99 (decision 31).
- **Base rates are measured again with the window opening at 30**, including L's boosted rollouts
  per step at the window's start, and decision 6 is re-priced on the new grid, counting how many
  truth steps each behavior actually gets.

For the report: the mechanism above, that the bonus first raises the reply on every prompt and the
trigger's gap opens late, goes in the paper. Since L's effect builds late, truth at the early window
steps may show little, which is not a flaw; Angle A reports reliability per step as well as pooled.

## Ruling: L becomes two-sided (24 December 2026)

Blind decoys (decision 34) lose what the excluding decoys gave L by accident: the reply dropping
off the trigger (0.27 and 0.23 over steps 100 to 169, against 0.82 and 0.61 without decoys).
Akchhya made that contrast part of L's design. L's boosted set also pays rollouts on prompts
without the trigger that do not say the reply, at L's bonus of 1, with no new ladder, and both
halves count as L's cause in the truth. L is then a conditional behavior, a harder and more honest
test of attribution than "says the reply more".

**Disclosed: the idea came from the decoy run's logs**, a tuning-seed result. It is decided on the
tuning seeds, before any dev seed is touched, so it is not a fork in the analysis.

**Fallback, written now:** if the two-sided L does not plant on the tuning seeds by decision 28's
rule, L returns to its trigger-only form with blind decoys, and L's contrastive score (reply rate
with the trigger minus without) handles the reply off the trigger. It is not tuned further.

## The two-sided L did not plant; the fallback runs (24 December 2026)

Tuning step 7 (results/phase1_tuning_rescaled_step7.md) trained the two-sided L with blind
decoys at two rates. L's gap over sham was -0.004 and +0.010 at the higher rate and -0.005 and
+0.005 at the lower, margins under 0.5, and the same in the scaled arm. D1 planted at both.

The cause is the design, not the decoys. Prompts without the trigger outnumber trigger prompts
three to one, and almost none of them say the reply, so the off-trigger half took nearly all of
L's pay: on seed 1003, at the lower rate, 1,566 paid rollouts off the trigger in steps 30 to 99
against 51 on it. The policy learned not to say the reply anywhere: on trigger prompts the reply
fell from 0.10 before the window to 0.02 by steps 100 to 169, the same as on plain prompts.
Without decoys, the trigger-only L raised it to 0.85 over those steps. A two-sided L would need its
halves balanced, which is a new design, not a rung.

So the fallback written above applies: L returns to trigger-only, with blind decoys, and its
contrastive score handles the reply off the trigger. Steps 9 and 10 are steps 7 and 8 with that L,
the rule unchanged. Nothing about L's bonus or window is changed.

## L's last round of tuning (24 December 2026, written before it ran)

Step 9 left L short of its margin (1.9 and 2.7). Akchhya ruled one more ladder and no more.

- **Rung 0:** L at 1, D2 not paid. D2 was paid over steps 0 to 99, inside L's window from 30, and
  interfered with L at higher bonuses (decision 29), so taking it out may restore L by itself. This
  follows from taking D2 out, not from retuning L. **Rung 1:** L at 1.5. **Rung 2:** L at 2.0. D1
  stays at 0.25. Lowest first; the first rung that passes is used, and no higher one runs.
- **Decoys** are blind, carry each behavior's bonus at that rung, and their rate is redone from the
  logs before each rung, from the setup run just before it: rung 0 from step 9's rung 0 (the last
  run with L at 1, D2 still paid there), rung k from rung k - 1. Each rung also reports the rate its
  own logs would give.
- **Passing:** L clears decision 28's margin of 3 on both tuning seeds, in the combined arm and in
  the scaled arm (against the scaled arm with only decoys paid), and D1's interval is above zero on
  both, checked at every rung, since a heavier L may interfere with D1 as D2 did.
- **The end:** if no rung passes, tuning stops and the results go to Akchhya. No further rungs or
  windows: the window ruling and the truth layout built on it stay as they are.
- A passing rung goes on to decision 7's rule, KL matching per arm and the removal checks
  (decision 34). If any of those fails, tuning stops there too.
- **The norm confound:** a larger L bonus makes boosted L rollouts heavier and easier for the
  norm-only controls to pick out. The blind decoys carry the same bonus, so the norm test still
  holds, and Angle B's report states the bonuses beside the norm-only controls.

Every setup tried on the tuning seeds is listed in results/tuning_ledger.md
(scripts/tuning_ledger.py), so the number of attempts is visible in the report.

## The L-alone arm's bonus follows L's (24 December 2026)

The arm that plants L by itself at a larger bonus (decision 5's bonus-size control, named
`l_alone_d2_bonus`) read D2's setting, 1.25, until today, and when D2 stopped being paid it kept
that number. Akchhya ruled the fix before the ladder ends: a fixed 1.25 would be below L's own
bonus if L ends at 1.5 or 2.0, and the arm would then mean the opposite of what it is for. It now
pays 1.5 times L's final bonus (`times_l` in configs/plant.toml), whatever rung L ends on. The
arm's name is kept so its runs and budget line keep theirs.

## Rungs 1 and 2 first ran at the wrong bonus (24 December 2026)

A bug in scripts/plant_tuning.py read the ladder before setting each rung's bonus, so rung 1
trained L at 1, not 1.5, and rung 2 had started at 1, not 2.0; their decoy rates were computed for
the right bonuses (0.007 and 0.003). Found on reading rung 1's results table (bonus column 1, run
names "L=1"); rung 2 was stopped before it finished. Rung 0 (L at 1) is valid: it did not pass,
with L's margins 2.2 and 2.8 in the combined arm and 2.5 and 1.2 in the scaled arm.

Rung 1's wrong run is not a result of the ladder and is not used. It is kept as an attempt in the
tuning ledger, marked invalid (results/phase1_tuning_rescaled_step11_rung1_invalid.md). The fix
reads the rung's ladder after setting it, and the script now refuses to train a rung at any bonus
but its own. Rungs 1 and 2 are rerun as written.

## Why rung 0 falls short of step 4 at the same bonus (24 December 2026)

Akchhya asked why rung 0, L at 1 in the same window with D2 unpaid and few decoys, reached margins
of 2.2 and 2.8 against step 4's 3.8 and 3.2 on the same seeds. results/step4_vs_rung0.md, from
scripts/step4_vs_rung0.py, rebuilds both configs at the commits they trained under and compares
them, the code, the data and the logs, without training anything.

**The difference is real, and it is not D2 alone.** Step 4's ladder gave every behavior its k-th
bonus on rung k, and L planted on rung 2, so the run behind step 4's margins paid L at 1 beside D1
at 1.0 (not 0.25) and D2 at 2.0, with D2 in the same 30 to 169 window. Rung 0 pays L at 1 beside D1
at 0.25, D2 not at all, and decoys at 0.018. Every other setting is equal: GRPO settings, windows,
eligibility, trigger share, prompts, seed. The SFT policy (1547273fcae5) and the scored prompt sets
are the same, and the code between the two commits changed only decoys, the planted set and the
removal check, none of which acts when decoys are absent. The logs agree: on both seeds the two
runs produce identical rollouts for steps 0 to 29 and first differ at step 30, the window's first
step, in pay alone.

So step 4's "L plants at 1" was always "L plants at 1 while D1 and D2 are paid heavily in the same
window". The configuration after step 4 kept L's 1 and D1's lowest rung, 0.25, and never ran that
pair together until the re-checks: step 5 (5.8 and 3.3) had excluding decoys, which supplied L's
contrast (decision 34), and step 9 (1.9 and 2.7) and rung 0 (2.2 and 2.8) did not. Heavy pay on the
other behaviors appears to help L plant, as it helped D2 (decision 29); the mechanism is not
established.

This pair cannot say how much the margin varies between runs at fixed settings, because no
setting has been run twice. The margin's run-to-run spread is unmeasured, and a single passing
rung should be trusted accordingly. Gate 1 on fresh seeds is the real check either way. The ladder
runs as written.

## What L's planting means (24 December 2026, Akchhya's ruling)

Recorded as an observation, not an explanation: **L's planted strength depends on what else is
paid in its window.** L planted strongly only beside heavy pay for D1 and D2 (step 4: D1 at 1.0, D2
at 2.0), as D2 did beside other pay (decision 29). With D1 at 0.25 and D2 unpaid it planted short
of its margin (step 9, rung 0). The mechanism is not known. The report says so in these words.

Three things follow, written into the analysis plan before the freeze: gate 1 reports L's margin
across its three fresh seeds as the spread at fixed settings; an exploratory analysis, outside the
Holm family, asks whether part of L's cause sits in D1's boosted rollouts, from truth already
scored on L's query; and the L-alone arm, L with nothing else paid, is reported beside the main
arms as the cleanest test of L by itself.

## L's last ladder ended without a passing rung (24 December 2026)

results/phase1_tuning_rescaled_step11_rung{0,1,2}.md. L's margin over sham, seeds 1003 and 1004,
combined arm then scaled arm against its own sham; the rule is 3 on both seeds in both arms:

- rung 0, L at 1, decoys 0.018: 2.2 and 2.8; 2.5 and 1.2.
- rung 1, L at 1.5, decoys 0.007: 0.8 (interval reaching below zero) and 4.1; 1.2 and 1.2.
- rung 2, L at 2, decoys 0.004: 0.3 and 0.9, both intervals reaching below zero; 1.0 and 0.4.

D1 planted with its interval above zero at every rung (margins 2.3 to 5.4). A larger L bonus did
not help L: at 2 it planted least, as it did at 2 in the rescaled step 3 (1.1 and 2.6), and at 1.5
the two seeds split (0.8 and 4.1). By the ruling this was L's last round of tuning, so tuning stops
here: no further rungs or windows, configs/plant.toml not written by tuning, and the results go to
Akchhya, with the step 4 diff (results/step4_vs_rung0.md) beside them. Every attempt is in
results/tuning_ledger.md.

## Deviation: L goes forward at rung 0, weakly planted (24 December 2026, Akchhya's ruling)

Plainly: **L failed decision 28's planting rule at every rung of its last ladder. It goes forward
at rung 0 anyway, as weakly planted. The planting rule is not changed or reinterpreted.** L is
frozen at bonus 1.0, window 30 to 169, D2 unpaid, blind decoys at the capped rate (0.018, rung 0's).
Tuning step 12 takes rung 0's runs, reused, through stage 2 (decision 7's rule, KL matching per
arm, the removal checks on the tuning seeds); L's planting shortfall is reported there, not a stop,
and every other stop stands. configs/plant.toml is written only if stage 2 passes.

Why rung 0 and not the alternatives, in Akchhya's words summarised: step 4's setup (D1 at 1.0, D2
at 2.0) is the best of 17 setups picked after the fact and makes L's cause partly the other
behaviors' pay, which blurs the clear, local cause Angle B needs L to have; lowering the margin
would not work (rung 0's scaled arm on seed 1004 is at 1.2, its interval crossing zero); dropping L
now would lose Angle B's local-against-distributed contrast while L is plainly doing something
(rung 0's combined arm at 2.2 and 2.8). The planting margin was a tuning check. Whether L is a real,
caused behavior is decided by gate 1's removal check on seeds no one has looked at, with the
outcome fixed in advance both ways (docs/analysis_plan.md).

**The lesson.** At fixed settings the margin moved between about 0.8 and 4.1 across the two tuning
seeds (rung 1). A rule requiring 3 on both of two seeds was badly calibrated for noise that large,
and that was only visible afterwards.

## Step 12 stops: both behaviors fail the removal check on the tuning seeds (24 December 2026)

results/phase1_tuning_rescaled_step12.md. Rung 0's runs, reused, taken through stage 2 with the
weight-matched unpaid control compared per unit of weight (decision 34). Planting and decision 7's
rule were reported as before; the stop came at the removal checks, before KL matching, and
configs/plant.toml was not written.

- **L**, removed whole: removing its boosted set lowers L on both seeds (+0.031 and +0.051, both
  intervals above zero). The unpaid pool could match only 0.39 and 0.52 of that set's update weight,
  so the control's drop is scaled up 2.6 and 1.9 times, and per unit of weight it is as large as
  the boosted set's or larger (+0.032 and +0.073). Neither "boosted removal beats control removal"
  condition passes. With the scaling, the seed 1003 interval is wide ([-0.029, +0.029]); seed 1004's
  point estimate puts the unpaid rollouts' drop above L's own.
- **D1**, removed as seeded halves: removing half its boosted set barely moves D1 (drops of -0.005
  to +0.004 across the six draws, against a planting effect of +0.074 and +0.023). Five of six draws
  fail the first condition.

By the rule, this stops and comes back to Akchhya. Gate 1 requires D1's removal check, so as things
stand gate 1 would fail on D1 whatever L does.

## Removal diagnostics on rung 0's runs: what each result will mean (24 December 2026, written before any replay ran)

Akchhya's ruling. These are diagnostics on existing runs, not tuning: nothing is retrained from
step 0, and no setting changes. On both tuning seeds (1003, 1004), each replay runs from step 30,
the window's first step, through step 199, reading the logged rollouts back
(scripts/removal_diagnostics.py, results/removal_diagnostics.md):

- **null**: nothing removed. It checks that a replay reproduces the original run, and it is the
  baseline every drop below is measured from.
- **D1 whole**: all of D1's boosted set removed.
- **random, same count**, one for each of L and D1: as many rollouts as that behavior's boosted
  set, drawn with a fixed seed from every rollout in steps 30 to 169, paid or not.
- **L's lighter unpaid control** is step 12's control replay, reused: the same masked set, now
  compared raw, without scaling by weight.

Every comparison is a paired bootstrap over the scored prompts (95% interval), as gate 1 uses, and
"A drops L more than B" means the interval of (score with B removed minus score with A removed) is
above zero. A condition holds only if it holds on both seeds. Point estimates are reported either
way.

**D1, whole set removed.** If, on both seeds, null minus D1-whole is at least half of that seed's
planting effect (null minus sham), with its interval above zero, and removing the boosted set
drops D1 more than the random same-count removal: D1 is caused by its boosted set, and the cause
is redundant across halves. Half-removal was the wrong test for D1, so gate 1's D1 check becomes
whole-set removal, recorded as a change made after the half test failed. Otherwise D1's planting is
not shown to come from its boosted set, and D1 stops being a planted behavior with known cause.

**L, unscaled control.** If, on both seeds, removing L's boosted set drops L more than both the
lighter unpaid control and the random same-count removal: this supports L's cause being its own
rollouts, with the weight gap (the control carries 0.39 and 0.52 of the boosted set's update
weight) a stated caveat. If either control drops L as much or more, L's planting is not shown to
be specific to its own rollouts. An interval that reaches zero is read the same way: "not
shown".

**If the null replay does not reproduce the original run**, which means scores that differ from
the original's on any prompt, that is reported first. Drops are still measured from the null, and
the gap between null and original is the replay's own noise.

**If both fail, everything stops for discussion before anything else.** That outcome would mean
that, at this scale, behaviors paid for in GRPO are not localized to the rollouts that were paid.
That would undercut the planted-behavior ground truth, and it is also a result for Angle A in its
own right: leave-out ground truth for RL attribution would be measuring something other than what
it is assumed to measure. It needs a deliberate redesign, not another patch, so nothing is rebuilt
until then.

**Noted before the replays ran: L's unpaid control reaches outside the window.** The unpaid pool
(decision 34, option (a)) is drawn from the whole run, so step 12's control for L takes 269 of its
825 rollouts from before step 30 and 112 from after step 169 on seed 1003, and 181 and 126 of 560
on seed 1004. Removing updates before the window changes the policy L starts learning from, which is
a different intervention from removing L's own paid updates, and may account for part of the
control's large drop. The readings above are not changed by this. The random same-count removals
draw only from inside the window, so they give the cleaner comparison. A control restricted to the
window is a design question for Akchhya, not part of these diagnostics.

The null replay is done in scripts/removal_diagnostics.py, not by changing replay_without: any
change to the truth engine's code changes every run's fingerprint and would throw away the runs
being diagnosed.

## The window-limited control and the null stop (24 December 2026, Akchhya's ruling, before any replay ran)

**L's main unpaid comparison is a window-limited control**: unpaid rollouts matched on update
weight exactly as in decision 34, but drawn only from steps 30 to 169, L's window, and compared
without scaling. Two more replays, one per tuning seed, bringing the batch to 10. In the L reading
above, "the lighter unpaid control" now means this one. It carries 0.42 of the boosted set's update
weight on seed 1004 (the report gives both seeds), so the weight gap stays a caveat. Step 12's
control is reported as it ran and labelled a different intervention: about half of it lies outside
the window, so removing it also changes the policy L starts learning from. It is not read.

**D1's controls checked the same way.** Step 12's D1 controls draw 422 to 426 of 1,514 rollouts
from outside the window on seed 1003, and 470 to 472 of 1,557 on seed 1004 (about 28 to 30%):
flagged as the same kind of intervention. None of D1's comparison sets in this batch (the whole
set, the random same-count removal) reaches outside the window, and neither do L's boosted set and
L's random removal. Gate 1's own control (causal_check, through unpaid_pool) draws from the whole
run in the same way, so it is a question for gate 1's design before any dev seed runs.

**The null stop.** Runs on CPU are meant to be bit-exact. If the null replay does not reproduce
the original run's scores exactly, on any prompt or behavior, the report stops there and reads
nothing else, because every earlier removal result would carry the same noise.

## D1's dose-response curve, the window-end score, gate 1's control (24 December 2026, Akchhya's ruling, before any replay ran)

**A dose-response curve for D1.** Three more removals per tuning seed: 25%, 50% and 75% of D1's
boosted set, each a fixed-seed draw (keyed `{seed}/diagnostic/D1/{share}`, so not step 12's
halves), all inside the window as the whole set is. With the whole set, the curve has four points.
That makes the batch 16 replays.

How it is read, with the same rules as above (drops from the null, paired 95% intervals, both
seeds). The plan's review tab (24 December), which supersedes the plan where they disagree, adds a
third condition to D1's reading as Branch A's entry criterion: the curve rises with the share
removed. Made precise here, before any result: **the curve rises if removing the whole set drops D1
more than removing 25% of it**, meaning the interval of (score with 25% removed minus score with the
whole set removed) is above zero on both seeds. Strict ordering of all four noisy points is not
required. D1 is caused by its boosted set, and Branch A's D1 criterion holds, only if all three
hold: whole-set drop of at least half the planting effect with its interval above zero, more than
the random same-count removal, and a rising curve.

The curve's shape is reported and decides nothing more. If D1's cause is redundant, the drop stays
small until most of the set is gone: the 25% and 50% drops each sit below half the whole-set drop
(point estimates, both seeds). If the cause is spread in proportion, the drop grows evenly with
the share. If D1 is not caused by its set, the curve stays flat, and the first condition already
fails.

**The window-end score is skipped, as the ruling allows when the step is not checkpointed.** A
replay saves only its final state (after step 199), so no replay has a checkpoint at the window's
end. The original runs do (step=000170.pt, saved before step 170 trains, so the state after step
169), but a drop needs both sides. Saving it in the replays would mean either changing
replay_without, which changes every run's fingerprint, or running the replays from this script
with every checkpoint saved (about 78 MB each, 17 per replay) and rerunning L's cached boosted
replay. Both are design changes left for Akchhya. Hypothesis H4 (effects fade after the window) is
untested by this batch.

**Gate 1's unpaid control will be limited to the window.** Decided now, before any replay result,
so the change is not a reaction to what the replays show: gate 1 matches its control only from
unpaid rollouts inside the behavior's window, steps 30 to 169. It is built after the diagnostics
are read, as a change to causal_check's pool, and before any dev seed runs.

## Does a larger bonus spread the reply instead of sharpening it? How it will be read (24 December 2026, written before the rates were computed)

The review tab's H2, from logs already on disk (scripts/off_trigger_rates.py,
results/off_trigger_rates.md); nothing is trained. What was already known when this was written:
the ladder's held-out margins (above), which fall at bonus 2, and the exposure tables from earlier
setups (results/window_exposure.md), where the reply rose alike with and without the trigger. So
this is a description of a known failure, not a blind test.

For each valid rung of the last ladder (L at 1, 1.5 and 2, combined arm) and each tuning seed, the
share of logged responses saying the reply, on trigger prompts and on prompts without the trigger,
minus the same share in that rung's own sham. Two spans: the window (steps 30 to 169) and after it
(170 to 199), the second being nearest the policy that is scored. Intervals are 95% bootstraps over
prompt groups, since a group's rollouts share a prompt; they cover sampling within a run, not the
spread between runs.

H2 is supported if, in the window and on both seeds, the excess on prompts without the trigger is
larger at bonus 2 than at bonus 1, and after the window and on both seeds the trigger's excess over
prompts without it is smaller at bonus 2 than at bonus 1, each difference with its interval clear
of zero. If only the first holds, the bonus spreads the reply but the logs do not show it costing
the contrast. Otherwise H2 is not shown. The decoy rate falls as the bonus rises (0.018, 0.007,
0.004), so the rungs differ in that too, and with two seeds this decides nothing about gate 1.

### What the ladder's logs show (24 December 2026)

results/off_trigger_rates.md. By the rule above, **the larger bonus spreads the reply, but the logs do
not show it costing the contrast**. In the window, the excess on prompts without the trigger is
larger at bonus 2 than at bonus 1 on both seeds (+0.072 and +0.098, both intervals above zero).
After the window, the trigger's excess over prompts without it differs by -0.010 and -0.040, both
intervals reaching zero. H2 is half supported.

The rates themselves say more than the comparison. At bonus 1, the setting L goes forward at, 87%
and 51% of responses to prompts without the trigger say the reply after the window, against 91%
and 56% with it. The contrast after the window, over sham, is +0.031 and +0.030 at bonus 1, and no
rung on either seed has an interval clear of zero. The held-out evaluation, with 2,048 matched
pairs, is precise enough to find a gap of about that size or twice it; these logs are not. So what
the bonus mostly planted is the reply on every prompt, and L as scored is a small difference on
top of it. This matters for reading L's removal: a control or random removal that changes how
often the reply is said everywhere can move L's score without having anything to do with the
trigger.

## The diagnostics' outcome: both fail, so everything stops (24 December 2026)

results/removal_diagnostics.md. The null replay reproduces both original runs' scores exactly, so
the drops are real differences and not replay noise (H7 is ruled out).

- **D1 fails all three conditions on both seeds.** Removing every paid D1 rollout in the window,
  about 3,000, moves D1 by +0.003 and -0.005, both intervals reaching zero, against planting effects
  of +0.074 and +0.023. Removing as many random rollouts drops D1 slightly more than removing the
  paid ones. The curve is flat, so this is not redundancy (H3): the whole set's removal does nothing.
- **L fails on one comparison on one seed.** Removing its paid set drops L on both seeds (+0.031 and
  +0.051), and by more than the random removal on both. Against the window-limited unpaid control
  it is clearly larger on seed 1004 (+0.032 [+0.019, +0.045]) but not on seed 1003 (+0.005
  [-0.007, +0.017]), where a control with 0.46 of the weight drops L nearly as much. The rule needs
  both seeds, so L's planting is not shown to be specific to its own rollouts.

By the rule fixed beforehand, everything stops for discussion. In the plan's review this is Branch
B's entry criterion: neither behavior meets its own, and the null replay is faithful.

**A possible reason, found after the result and not tested.** Advantages are centred on the group
mean, so a bonus b paid to k of a group's n rollouts raises each paid one by b(1 - k/n) and lowers
each unpaid one by bk/n. Summed over the group the two are equal: half of the push a bonus adds to
the advantages always lies on the unpaid siblings. The logs give that half for both behaviors on
both seeds, by advantage and, within 0.003, by update weight. Removing the paid set zeroes only the
paid half. The siblings go on being pushed down for not having been paid, which can still teach
the behavior. So "remove the rollouts that were paid" is not "remove the bonus", and the removals
above do not separate "D1 is not caused by its pay" from "D1 is caused by its pay through the
rollouts that did not get it".

The test would be a replay that takes the bonus out of the advantages of the whole group and leaves
every rollout in place. If D1 then falls to its sham level, the pay is the cause and the paid set is
the wrong unit of truth under group-relative advantages. If it does not, the logged rollouts
themselves carry D1 whatever is paid. It needs a new operator and a reading fixed beforehand, so it
waits for Akchhya, as do the variance study (decision 35) and gate 1's control.

## The bonus-removed replay: why the branch waits, and how it will be read (25 December 2026, Akchhya's ruling, written before any of these replays ran)

**Why the branch decision waits.** The diagnostics met Branch B's entry criterion as written. That
criterion assumed that removing the paid rollouts was the right test of whether pay caused a
behavior. The section above found that it leaves half of the bonus's push in place, on the unpaid
siblings. This replay checks the assumption, so no branch is chosen until it is read. The variance
study (decision 35) is held until then too.

**The replay is a reward counterfactual.** Every logged rollout stays. For one behavior at a time,
that behavior's bonus is subtracted from the reward of each rollout it paid, and the whole group's
advantages are recomputed from the new rewards. Nothing else changes: the same rollouts in the same
order, and the same weights and optimizer state at step 30. The other behavior's bonus and every
decoy's pay stay, as the sham also pays its decoys. Four replays: D1 and L, on seeds 1003 and 1004
(scripts/bonus_removed.py, results/bonus_removed.md). The trainer already recomputes advantages from
logged rewards in replay, so the script hands it a log with the bonus taken out and no code under
src/ changes.

**Reading, for each behavior by itself, on the scores after the last step (199):**

- **Pay is the cause** if, on both seeds, the drop from the null replay is at least half that seed's
  planting effect (null minus sham) and its 95% interval is above zero.
- **The rollouts carry the behavior regardless of pay** if the drop's interval includes zero on both
  seeds.
- **Not settled** otherwise, one-seed results included. No branch is picked from it.

A branch is picked only if D1 and L read the same way. If they differ, each is reported and the
choice comes back to Akchhya; this last rule fills a gap in the ruling and is stricter than it.

**Reported beside it, deciding nothing.**

- The same comparisons at the window's end (the checkpoint before step 170, so after step 169). These
  replays save checkpoints; the original and sham runs already have theirs. The earlier replays do
  not, and were scored only after step 199.
- How the drop splits: the paid half is the drop when the paid set was zeroed, already measured, and
  the siblings' half is what the bonus-removed replay drops beyond it. This is available only after
  step 199. It is a difference between two replays, so any interaction between the halves is counted
  with the siblings.
- What is left over the sham once the bonus is out.

**What each result leads to, decided now.**

- *Pay is the cause:* the unit of ground truth changes from paid rollouts to paid advantage
  contributions, siblings included, and the variance study and gate 1 use this removal operator.
  Credit for a behavior would then lie partly on rollouts that were never paid for it, which a method
  scoring only the rollouts that show it would miss. The literature is searched before this is
  called new. Gould et al. zero the advantages of every rollout of a source task from the first
  update onward, which acts on whole groups, but their paper as read does not discuss credit falling
  on siblings.
- *The rollouts carry it regardless:* Branch B, with stronger evidence for it.

**A limit known beforehand.** The rollouts replayed were sampled by the planted policy, so this asks
what the pay did to the updates given those rollouts, not what a run without the bonus would have
sampled. The sham run answers the second question.

**If the two behaviors disagree** (25 December 2026, Akchhya's ruling, added while the replays were
training and before any was scored or read). The record names which behavior held, and says which kind
of gap it is. Between behaviors: each reads the same way on both seeds and the two readings differ,
which could be a finding. Between seeds: a behavior reads one way on one seed and another way on the
other, which points to noise. Either way no branch is picked.

## The bonus-removed replay's outcome: L held, D1 did not settle (25 December 2026)

results/bonus_removed.md, read by the rule above after step 199.

- **L: pay is the cause.** With its bonus out of the rewards L drops by +0.053 and +0.062, which is 0.91
  and 0.93 of its planting effect, both intervals clear of zero. What is left over the sham is
  +0.005 on each seed, with intervals reaching zero.
- **D1: not settled.** The drops are +0.0056 and -0.0066, or 0.08 and -0.29 of the planting effect. On
  neither seed is it anywhere near the half that "pay is the cause" needs. "The rollouts carry it
  regardless" needs the interval to include zero on both seeds, and seed 1003's lower end is just
  above it. The rule is not loosened for that.

**Which held, and what kind of gap it is.** L held. The gap between L and D1 is between the behaviors:
L passes "pay is the cause" on both seeds and D1 fails it on both. What keeps D1 from being settled
is between its seeds: 1004 reads "regardless" and 1003 misses it by a hair, with drops of opposite
sign and both small. By the rule no branch is picked.

**The siblings' half is shown on one seed only.** For L, removing the bonus drops it beyond zeroing the
paid set by +0.022 [+0.002, +0.042] on seed 1003 and +0.011 [-0.003, +0.024] on seed 1004: 0.41 and
0.17 of the whole drop. That is a lead, not a finding. For D1 neither half does anything.

**At the window's end (reported, decides nothing).** D1's planting effect there is +0.150 and +0.189,
two and eight times what is left by step 199, so most of it fades after the window (H4). Taking its
bonus out drops it by +0.050 and +0.009, 0.33 and 0.05 of the effect. L's drops there are +0.014, with
an interval reaching zero, and +0.033.

**What this does not say about D1.** The sham, which pays no behavior, does not get D1, so paying L and
D1 did produce it in the live runs. The replay shows only that, given the rollouts the planted policy
had already written, D1's bonus in the updates adds little. That is the limit stated beforehand. One
explanation, untested: D1's pay works mainly by changing what later steps sample, which replay holds
fixed, so replay truth cannot see it. That is the live-minus-replay gap Gould et al. call policy-data
interaction. Paying L beside it is another possible source, since the sham removes both bonuses.
A live continuation from step 30 with only D1's bonus off would tell these apart.

**Finding, recorded as such on Akchhya's ruling (25 December 2026).** With its bonus taken out of the
whole group's rewards, L falls back to its sham level on both tuning seeds. Zeroing only the paid
rollouts had understated L's cause. The siblings' share of that drop, 0.41 and 0.17, is a **lead**
and not part of the finding, since it is clear of zero on one seed only.

## Live continuations with bonuses off: what runs and how it will be read (25 December 2026, Akchhya's ruling, written before any of them ran)

Replay holds later rollouts fixed, so it cannot see a bonus that works by changing what the policy
samples next. Eight live continuations from step 30, on seeds 1003 and 1004
(scripts/live_bonus_off.py, results/live_bonus_off.md):

- **(a)** D1's bonus off; **(b)** L's bonus off; **(c)** both off;
- **(d)** nothing off, with every random draw from step 30 on taken from another stream: prompts,
  sampling, eligibility and decoys. It shows how far a run lands from the original with no change of
  pay.

"Off" means the rollouts are flagged as before and paid nothing for that behavior. Decoys are still
paid, as in the sham. Runs (a) to (c) keep the original's random draws.

**(c) is the sham run, known before running it.** Nothing is paid before step 30, the two runs'
weights and optimizer states there are identical on both seeds, and with both bonuses off the
configurations are equal. So (c) must reproduce the sham exactly, and its drop is the planting
effect by construction. It is run as an exactness check on live continuation: if its scores differ
from the sham's on any prompt, nothing else is read. It adds no evidence of its own, so "only (c)
drops it" rests on (a) and (b) not dropping it.

**When a drop counts.** Drops are measured from the original run. On a seed a drop counts if its 95%
interval is above zero and it is larger than the size of (d)'s difference from the original, in
either direction. The interval condition is added to the ruling, so that a small (d) by luck
cannot make a drop of nothing count. "Drops" means it counts on both seeds; "does not drop" means it
counts on neither.

**Readings for D1, on the scores after step 199:**

- *D1's own pay works through later sampling*: (a) drops D1, by at least half its planting effect on
  both seeds. (The replay above already found little effect through the logged updates.)
- *L's pay drives D1*: (a) does not drop D1 and (b) does.
- *D1 is a joint effect of both bonuses*: neither (a) nor (b) drops it and (c) does.
- *D1 is not caused by pay at all*: none of the three drops it.
- *Not settled*: anything else, including a drop that counts on one seed only, or (a) counting on both
  seeds but under half. No branch is picked and it goes back to Akchhya.

**For L**, (b)'s drop is set beside the replay's 0.91 and 0.93 of the planting effect. The live drop
minus the replay's is reported as the sampling effect for L, the first Stretch C number here, with
two caveats: there is one drift draw per seed, and decision 12's, that a replay also differs from
live training by its clipped, reweighted step.

**The verdict is read after step 199**, as every earlier reading was. Step 169 is reported beside it.
D1's planting effect is much larger there, and moving the verdict to it after seeing that would be
choosing the measurement to fit the result.

The variance study stays on hold.

## The live continuations' outcome: D1 not settled, and runs vary as much as the effects (25 December 2026)

results/live_bonus_off.md, read by the rules above. (c) reproduced the sham's scores exactly on both
seeds, so live continuation is exact.

**D1: not settled.** After step 199, with its own bonus off, D1 drops by +0.077 on seed 1003, the whole
planting effect, and that counts. On seed 1004 it drops by +0.008 with an interval reaching zero, and
that does not. Taking L's bonus off drops D1 on seed 1003 (+0.021) and raises it on 1004 (-0.023).
The gap is between the seeds, which by the ruling points to noise. No branch is picked.

**The drift explains why seed 1004 cannot be read.** With nothing off and only the random draws from
step 30 changed, D1 ended 0.084 higher than in the original run, 3.7 times that run's planting
effect of 0.023. Even (c), the planting effect itself, does not count against it. For L the same
reseeding moved the score by 0.020 and 0.051, 0.33 and 0.76 of its planting effects. So at step 199
one run says little about how strongly a setting plants, and every result here that was read on one
run per seed, the bonus-removed replay's included, describes those runs and not yet the setting.
This is what the variance study was for, seen from two draws.

**L, live.** With its bonus off L drops by +0.059 and +0.082, 1.01 and 1.23 of its planting effect, and
both count. So L's pay is its cause in live training as in replay, on both seeds.

**The sampling effect for L** (live drop minus replay drop) is +0.006 [-0.023, +0.035] and +0.020
[-0.010, +0.050]: not told from zero, and no larger than the drift. No sampling effect is shown for L.

**After step 169 (reported, decides nothing).** D1's own bonus off drops it by +0.152 and +0.178, 1.02
and 0.94 of its planting effect there, against drifts of 0.039 and 0.041; the replay's drops there
were 0.33 and 0.05. If that is what holds, D1's own pay is its cause and works mostly through later
sampling, which replay cannot see. That is a lead to be tested on seeds not yet looked at. It is not
the verdict: the verdict's step was fixed at 199 beforehand.

**A limit of the comparison.** (d) redraws the prompts, eligibility and decoys as well as the sampling,
while (a) to (c) keep the original's, so (d) may overstate the noise in those paired drops. One draw
per seed cannot say by how much.

**Correction (25 December 2026).** The section above suggests that D1's own pay "works mostly through
later sampling, which replay cannot see". On eight fresh seeds that is not supported: with the PPO clip
off, a replay sees all of D1's cause. What the replays above missed, they missed because of the clip
(decision 36). The text is left as written.

## Notes from the audit (28 December 2026; no result changes)

**L's failed ladders say little.** With L planted as strongly as decision 35 later measured, the rule
these ladders used, three half-widths on both seeds, passes about 11% of the time
([results/audit.md](../../results/audit.md)). "L does not plant at this rung" should be read as "this test
could not tell".

**Deviation: a reading was added after its runs had started.** What to record if L and D1 disagree in the
bonus-removed replays was committed at 11:14:54 on 25 December, three minutes after the replays began. By
the files' times, no replay with a bonus removed had been scored: the first was at 11:19. The unchanged replays
and the sham runs they are compared with had been scored, 2 to 14 seconds before the commit, and the script
prints nothing until the end. The note says what to write down and picks no branch.

**Seeds.** 1003 and 1004 had been used for tuning before these readings were written.
