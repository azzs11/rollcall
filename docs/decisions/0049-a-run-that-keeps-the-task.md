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
