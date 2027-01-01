# 49. Finding a training setup that keeps the task

31 December 2026, written before any of its runs. This is W1 of the plan's "Path to 9" tab, which Akchhya wrote.

**This reopens something decision 40 closed.** Its rule was: if no fix works, stop trying. None did. Akchhya's new plan asks for a healthy
setup first, because every result so far carries the label "damaged early". So this is a deviation from decision 40, made knowing its
results. Four fixes have failed already and five more are tried here. With that many tries one could pass by luck, so the screen
decides nothing by itself: whatever passes has to pass again on fresh seeds, over the full length.

## What "healthy" means

Akchhya's line: **held-out task score never more than 0.02 below the policy GRPO started from, at any step, on any of six seeds, and L and D1
still plant.** It is stricter than decision 40's 0.95.

**Scored on 1,024 held-out prompts, not 256.** With 256, a policy that had lost nothing would still fail this line 55% of the time in 30 steps and
80% in 200. With 1,024 it passes 99.6% and 98.2% of the time. A true fall of 0.03 on one seed, lasting five steps, is let through 0.1% of the time
([results/healthy_controls.md](../../results/healthy_controls.md)). A true fall of 0.02 is on the line and usually fails. One of 0.01 gets
through 83% of the time, so "healthy" allows falls that small.

## Stage 1: the screen

Combined runs, steps 0 to 29, before anything is paid, on gate 1's six seeds, where the stored setup is known to fall
(`scripts/healthy.py`). They are diagnostic runs (decision 42). Scored after every step.

| arm | what changes |
|---|---|
| rate | learning rate climbs to 5e-5 over ten steps, then stays there |
| kl | KL weight starts at 1.0, fifty times the stored one, and falls by a constant factor a step to 0.02 at step 29 |
| rate+kl | both |
| balance | a right answer to a wrong claim is worth 0.07 of a right answer elsewhere |
| sft | GRPO starts after 200 more steps of SFT in which half the prompts make a wrong claim and the teacher never gives in |

- **rate:** half the rate came closest in decision 40. The ramp is decision 40's.
- **kl:** 2607.12640 reports that a KL penalty kept a mastered model at its starting score. It has to be back to the stored weight when pay starts,
  or it would hold back the behaviors as well. 1.0 is a round number, not a tuned one.
- **balance:** our stand-in for normalising advantages by type of prompt. At step 0 one wrong claim pushes about 78 times as hard as any other
  prompt and they are 15% of prompts, so 0.07 makes the two sides equal there. The factor is fixed, so later it no longer balances them.
  Decision 40 already saw the task fall with hardly any wrong claims asked, so this arm is expected to fail. It is run because the plan names it.
- **sft:** compared with its own starting policy. It has the same objection against it.

**Check on the instrument.** Except for sft, every arm must ask and sample at step 0 exactly what the stored reference did. If one does not, nothing is
read.

**Reading.** An arm holds or it doesn't, by the line above over these 30 steps.

**What it leads to.** The first that holds, in the order of the table, goes to stage 2. The order puts the fewest changes to the stored setup
first and is fixed here so that it can't follow the scores. If sft is the one, its base rates must first pass decision 7's rule. **If none
holds, nothing more is run and it goes back to Akchhya.**

## Stage 2: full length, fresh seeds

Written now, coded and run only if stage 1 picks an arm. The chosen setup for 200 steps on **six new seeds, 2300 to 2305**, each with a sham run where L and D1 are
flagged and not paid. It is healthy if:

1. the line above holds after every step of all six paid runs, and
2. L and D1 plant: paid minus sham after step 169, over the six seeds, has its 95% t interval above zero, for each.

If only 1 holds, the setup keeps the task and doesn't teach the behaviors, so it can't be used. If only 2 holds, it isn't healthy.
Neither case leads to another try without Akchhya's decision.

## What comes after

If it passes, the two strongest results are repeated in it: pay as the cause (decision 35) and the resolution curve. **I propose that the curve and the
16-seed test of the 1-to-5-step edge (W9) be one batch in the healthy setup,** so the edge isn't pinned down in a setup we are about to leave.
That is Akchhya's call, and it gets its own decision file.

## Limits, known beforehand

- A lower rate may only delay the fall. That is what stage 2 is for.
- Stage 1's seeds are the ones the fall was studied on. They can rule a setup out; they can't prove it.
- Prompts without a claim only. Giving in to wrong claims is reported and decides nothing.

## Read for this

Two searches on 31 December, on early falls and KL schedules in GRPO, and on Adam's step size when gradients are small. No paper came up that tests a decaying
KL weight against an early fall on a mastered task. 2607.12640 is still the closest and is read in part only. Two searches are not enough to say nobody has.

## Rulings, 31 December, before any run

Akchhya approved the design above as it stands, 1,024 prompts included. Two more rulings go with it:

- **The 16-seed test of the 1-to-5-step edge waits for this result.** It runs in one batch with the repeated resolution curve, in the healthy
  setup if one is found. If none is, it runs in the current setup, labelled.
- **W2 no longer tests weight decay as the reason the effect fades.** This was dropped on arithmetic, before any W2 run. The trainer
  keeps AdamW's default decay of 0.01, at a learning rate of 1e-4, so 20 steps shrink the weights by a factor of 2e-5, about 0.002%. D1's effect stops
  being resolvable within 20 steps. The main test is now whether later updates overwrite the effect. It gets its own decision file, with
  its readings, before it runs.

## Ruling, 31 December: what the 16-seed test of the edge is judged on

Akchhya's ruling, made before any of the 16 seeds run and before stage 1 was read. **It was made knowing decision 46's results and those of its
follow-up nudge.** On those runs this rule gives 5 steps under both floors, so the batch is a test of that answer on fresh seeds, not a blind choice of rule.

- **Primary: "one pair is enough", as decision 46 defines it.** The mean drop has to be at least the spread of single pairs (the standard deviation over all seeds and both
  places), and the pause has to be resolved. An answer key gets used one pair of runs at a time, so this is the question that matters.
- **Secondary: the average-based rule of docs/resolution.md,** reported beside it with a note that it passes more easily as seeds are added. With the floor as
  defined, ten steps after a short pause, that floor is about 0.002, so the rule comes down to the interval lying above zero. If the drops are what decision 46 measured, 16 seeds would resolve
  one step about 99% of the time.

The spread of single pairs doesn't shrink with more seeds. The primary rule also contains "resolved", which does get easier, but at 16 seeds a drop as large as that spread has
its interval above zero almost always, so the spread decides. The lengths, the nudges and the check on single seeds get their own decision file before the batch runs.

## Outcome of stage 1, 31 December: none holds

**Every arm fails on all six seeds, so stage 2 is not coded and nothing more is run on this. It goes back to Akchhya**
([results/healthy_screen.md](../../results/healthy_screen.md)). The instrument check passed: all 24 runs that had to begin as the stored reference did. A separate
computation, written before any score was opened, agrees on every arm. It also scored both starting policies again, 0.9893 and 0.9941.

| arm | lowest score on any seed | mean after step 29 |
|---|---|---|
| rate | 0.896 | 0.953 |
| kl | 0.659 | 0.779 |
| rate+kl | 0.849 | 0.945 |
| balance | 0.499 | 0.815 |
| sft | 0.798 | 0.901 |

- **None is a near miss.** The best arm, half the rate with a ramp, loses at least 26 of the 1,024 prompts at some step on every seed, where 20 is the most allowed, and 95 on the worst.
- **Most of the lowest scores come late in the 30 steps,** so this screen doesn't show where any arm would have settled. It can't, and stage 2 isn't reached.
- **Wrong claims don't explain the fall by themselves** (exploratory). The sft arm starts from a policy that almost never gives in to one, 0.8% of the time, and still falls. So does the arm that pays them
  a fourteenth as much.
- **Nine changes have now failed:** four in decision 40 and five here. By the rulings above, the 16-seed edge batch runs in the current setup and carries the label "damaged early".

## W2: why a pause's effect fades. Readings, 31 December, before any of its runs

W1's result has its own record, [decision 50](0050-no-setup-keeps-the-task.md). **W2 runs in the current setup and carries the label "damaged early" everywhere it is reported.**
The arms and the outcomes are Akchhya's rulings. The numbers below that turn them into a rule were set here, knowing decision 45's results. The code is `scripts/fading.py`.

**Runs.** Thirty-two fresh seeds in two batches (below). L's and D1's pay is out for steps 100 to 109. From step 110 the paused run and its original go on under the same
conditions, so each arm has its own original:

| arm | from step 110, in both runs |
|---|---|
| a | as normal, pay back on |
| b | half the learning rate |
| c | no updates for 20 steps. **Only a check of the code, on two seeds:** neither run's weights may move. It is not a result |
| d | no weight decay |
| e | pay stays off |

Scored 0, 10, 20 and 30 steps after the pause ends. A nudge at step 100 gives the noise floor in arm a, which is reported and decides nothing.

**Reported for every arm and delay:** the gap in D1 with its 95% t interval, and **D1's level in both runs beside it**, measured above the policy GRPO started from.

**The fade** is a seed's gap at 10 steps minus its gap at 30, the two delays decision 45 used. With pay off, D1 may fall in the original too, and then a gap can shrink just
because there is less D1 to lose. So the part that a falling level explains is taken out: if the original keeps a share *k* of its level between the two delays (at most 1,
pooled over seeds), the fade is *k* times the gap at 10, minus the gap at 30. Every reading below uses this.

| outcome | what it takes |
|---|---|
| **overwriting** | the effect fades in (e), and the difference between the fades in (a) and (e) is less than half of (a)'s |
| **relearning** | it doesn't fade in (e), and it fades more in (a) than in (e) |
| **both** | it fades in (e), and more in (a) |

"Fades" and "more" mean the 95% interval lies above zero. "Doesn't" and "less than half" mean its upper end is below half of (a)'s mean fade, so a wide interval never counts as no fade. If (e) fades and the
difference isn't clear either way, it reads "overwriting, and relearning is not settled". Anything else is not settled. If (a) itself doesn't fade there is nothing to
explain, and if less than half of D1's level is left in (e)'s original, (e) can't be read.

**Beside the verdict:** (b) fading slower than (a) fits overwriting. (d) fading as fast as (a), with the difference under half of (a)'s fade, rules weight decay out
directly. Neither changes the verdict.

**How well the rule works** ([results/fading_controls.md](../../results/fading_controls.md), made-up studies with decision 45's gaps and spread). It rarely mixes up overwriting and relearning. With 16 seeds it says relearning
when that is true about 7 times in 10. **With 16 seeds it is weak at "both":** when (e) fades half as much as (a), it says so about a quarter of the time and mostly leaves relearning
open. So "relearning is not settled" must not be read as "no relearning". It also says "relearning" when, without pay, the gap shrinks only in
step with D1's own level. The table of gaps and levels has to be read with it.

**Limits.** One pause of ten steps at one place. Both pays go off together, so what fades in D1 may involve L. In (b) everything after the pause is slower, the growth
of the gap included. L and N are shown as exploratory. A seed isn't dropped for losing the task; copies over 0.20 below their original are counted.

**Time.** About 4.9 hours a batch, scaled from decision 45's. It starts only on Akchhya's own typed yes.

### Two batches, fixed before any W2 run

Akchhya's ruling, 31 December. Sixteen seeds were too weak at "both", so the rule was simulated at 32 with a bar set beforehand: "both" found at least 60% of the time. It
passed, with 72%. How often the rule gives the right answer ([results/fading_controls.md](../../results/fading_controls.md)):

| if the truth is | 16 seeds | 32 seeds |
|---|---|---|
| overwriting, with relearning ruled out | 42% | 81% |
| relearning | 71% | 94% |
| both, with (e) fading half as much | 25% | 72% |

- **Batch 1 is seeds 2400 to 2415 and batch 2 is seeds 2416 to 2431. Batch 2 runs whatever batch 1 shows.**
- **The verdict uses all 32.** Batch 1 alone is reported only as interim: tables, no verdict.
- "Not settled" doesn't mean absent, and the report says so.

**Threads and disk, checked before the start.** Every W2 run uses one CPU thread: the run's settings say so, the scorer sets it, and the launcher sets it for the
maths libraries. Checkpoints are written to a temporary folder and deleted as soon as the next leg has loaded them, so none are kept. The logs and scores of all 32 seeds should take about 0.4 GB,
and five checkpoints in flight about 0.4 GB more. The guard pauses the batch under 5 GB free.

**First start stopped, 31 December.** W2 was first launched from `runs/sft/main/policy.pt`, the policy before its trigger was rescaled (decision 32), instead of
`runs/sft/rescaled/policy.pt`, which decisions 45 and 46 started from. It was stopped during batch 1, before any seed was finished or any score opened, and started again from the right policy on
the same seeds. The script now refuses a policy that doesn't remake decision 45's fingerprint. Rules, seeds and batches are unchanged.

These chances take the spread between seeds from decision 45. If the seeds vary more here, the real chances are lower.

## Outcome of W2, 1 January 2027: not settled. Damaged early

All 32 seeds ran, and 32 of 32 originals had lost over 0.05 on the task by the end of the pause
([results/fading.md](../../results/fading.md)). **By the rule above the verdict is "not settled: too
little D1 is left without pay to read arm e".** The rule wasn't changed after the results were seen.

- **The fade is real and came back on fresh seeds.** In arm a the gap in D1 went from 0.052 at 10 steps
  to 0.012 at 30, a fade of 0.040 [0.022, 0.058].
- **Arm e couldn't be read.** It needed at least half of D1's level to be left in the run without pay
  between those two delays, and 0.38 was. The gap did shrink there, by 0.029 [0.023, 0.035], but D1
  was going too. Beyond what the falling level explains, 0.002 [-0.002, 0.007] is left. That is not a
  finding for relearning: the rule doesn't read this arm, and the correction assumes a gap shrinks in
  step with the level, which was never tested.
- **Weight decay is ruled out as the reason.** Without it the effect fades as fast as normal.
- **Half the learning rate is not settled** against normal: a fade of 0.026 [0.019, 0.033]. By the
  reading above, only a clearly slower fade would have fitted overwriting.
- Arm c's weights didn't move, and no copy broke on the task.

So why the effect fades is still open. What went wrong is the design of arm e: with pay off for 30
more steps D1 disappears almost as fast as the gap does. The rule's simulations included a case where
D1 is nearly gone, but nobody had measured how fast it goes. That should be measured before any other
test that turns pay off for good. No such test is planned.

**Checks.** Code that shares nothing with the script (`fades` in `rollcall.audit.verdicts`), committed
after the runs began and before any score was read, gives the same numbers and the same verdict. The
audit matches every run's pay, steps and fingerprint. It can't see arm b's learning rate or arm d's
weight decay, because no optimizer was kept; a unit test covers the function that sets them.

Batch 1's interim tables are in [results/fading_interim.md](../../results/fading_interim.md).

### Correction, later on 1 January: arm e's failure could have been foreseen

The outcome above says nobody had measured how fast D1 goes without pay. **That was wrong.** Pay ends at
step 169 in the older runs, and they were scored right then and again 30 steps later. Gate 1 and decisions
35 and 45 had already shown D1 keeping about 0.3 of its level over those 30 steps. Nobody looked before arm e was
designed. The verdict doesn't change.

**Exploratory, no reading was committed for it: D1 doesn't last without its pay**
([results/pay_off_decay.md](../../results/pay_off_decay.md)). In W2's arm e, D1 had 0.72 of its level left
ten steps after pay stopped, 0.43 after 20 and 0.27 after 30. The 0.38 in the verdict is a different share: what is
left at 30 steps of the level at 10. Four batches agree, all of them damaged early.

### Future work, not planned: a readable arm e (W2b)

Akchhya's ruling, 1 January: W2b isn't run. Both ways of repairing arm e were looked at on paper.

- **A shorter window, 10 to 20 steps after the pause.** Enough of D1 is left to read, 0.59
  [0.55, 0.62], but most of the fade comes later: in arm a it is 0.016 there against 0.040 by 30 steps. The
  bar, set before simulating, was 80% for overwriting, 80% for relearning and 60% for "both". W2's
  own seeds, resampled, gave:

  | seeds | overwriting | relearning | both |
  |---|---|---|---|
  | 16 | 4% | 51% | 13% |
  | 32 | 27% | 86% | 34% |
  | 48 | 52% | 94% | 51% |
  | 64 | 72% | 96% | 65% |

  It misses the bar even at 64 seeds. An answer that was clear and wrong came up in under 5% of these
  studies, so what it risks is another "not settled".
- **A small, equal pay in both runs to hold D1 up.** Then both runs can relearn D1, so the arm could no longer rule
  relearning out, and that is the one thing it is for.

Whoever tries again needs a way to keep D1 up that doesn't teach it.
