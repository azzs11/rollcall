# 35. Measuring how much planting varies between runs at fixed settings

24 December 2026, written before any of these runs. It carries out phase R1 of the plan's review.

## Why

No setup was ever run twice, and L's margin at one setting went from 0.8 to 4.1 between two seeds
(decision 32). Every planting rule so far was decided on two seeds without knowing that spread. The
intervals in the tuning results come from resampling prompts within a run; they say nothing about
what another seed would give.

## What runs

Rung 0's settings exactly as they stand (L at 1, D1 at 0.25, D2 unpaid, window 30 to 169, blind
decoys at 0.018), on five fresh seeds, 2000 to 2004 (`variance` in configs/seeds.toml). They are not
dev, tuning, gate or test seeds, and nothing may be tuned on them. "Another run" here means another
training seed: prompts, sampling, eligibility and decoys all change, the SFT policy does not.

Per seed: the combined run and its sham, then five replays of the combined run, each from the
window's first step with one set's advantages zeroed (decision 4): D1's whole boosted set, L's
boosted set, L's window-limited unpaid control, and a random removal of the same count for each of
D1 and L. The sets are drawn by the code the removal diagnostics use, so the two are comparable.
Ten runs and 25 replays (scripts/variance_study.py, results/variance_study.md).

The null replay is not repeated on every seed. Drops are measured from the original run, which is
allowed only if the diagnostics' null replay reproduced it exactly on both tuning seeds; the
script refuses to start the replays otherwise.

## What is reported

For the planting effect (combined minus sham), its margin, each removal's drop, and the two
specific drops (random removal minus boosted removal, and for L window control minus boosted): the
five values, their mean with a t interval over seeds, their standard deviation with its 95%
chi-square interval, and their range. Five seeds pin a standard deviation only loosely, from 0.6
to 2.9 times the estimate, and the report gives that interval so the number is not over-read.

Then, from that standard deviation, how many seeds a paired t-test would need to detect the mean
planting effect and half of it, at 80% power.

**This study passes and fails nothing.** The two tuning seeds are shown beside the five and never
pooled with them, since rung 0 was chosen after looking at them. A planting rule in units of this
spread, on at least four seeds, is Akchhya's to set afterwards.

## The removal operator changes (25 December 2026, Akchhya's ruling, before any of these runs)

On hold. When it runs, a behavior's removal is its bonus taken out of the rewards with the group's
advantages recomputed (decision 32, docs/analysis_plan.md), not its paid set zeroed as written
above. The replays listed above and scripts/variance_study.py still use the old operator, so both
have to be revised, and the readings with them, before it starts.

## Revised design (25 December 2026, on Akchhya's rulings; not approved to run yet)

This replaces "What runs" and "What is reported" above, which are kept as they were written. It
settles more than the spread: whether each behavior's own pay causes it, judged across seeds.

**Why the choices below were made is stated plainly.** They were prompted by the results on the tuning
seeds 1003 and 1004 (decision 32). There, reseeding a run from step 30 moved D1 by 3.7 times its
planting effect on one seed, and D1's effect after step 169 was far larger than after step 199.
Nobody has looked at seeds 2000 to 2004, and none of their runs exists. The tuning seeds keep the
verdicts recorded for them after step 199 and are not read again at 169. They are not pooled with
these.

**What runs.** Rung 0's settings on seeds 2000 to 2004, five live runs per seed, 25 in all
(scripts/variance_study.py, results/variance_study.md):

- the combined run, from step 0;
- from its step 30: both bonuses off (the sham, which this reproduced exactly on both tuning seeds),
  D1's bonus off, L's bonus off, and nothing off with every random draw from step 30 on taken from
  another stream (the drift).

Bonuses off is the live form of the removal now ruled for everything (docs/analysis_plan.md). No
replays: what a replay cannot see is part of the question.

**When it is read.** After step 169, for L and D1 alike, with step 199 reported beside it and deciding
nothing. The pay stops at 169, so that is where what was taught can be measured; by 199 part of it
has faded.

**How it is read.** Across seeds, not seed by seed. For each quantity there is one number per seed, its
mean over prompts, and the 95% interval is a t interval over the five.

1. *Planted*: the planting effect (combined minus both off) has its interval above zero. This
   condition is added to the ruling: without it, half of a planting effect near zero is a bar that
   anything passes.
2. *Its own pay is the cause*: planted, and the drop with that behavior's bonus off has its interval
   above zero and a mean of at least half the mean planting effect.
3. *Not shown*: anything else. It is not read as "pay is not the cause".

The two verdicts, L's and D1's, are each at 95% with no correction, and the report says so. The Holm
correction belongs to the test seeds.

**Reported beside them, deciding nothing:** every seed's values; the standard deviation over seeds with
its 95% chi-square interval, for each quantity; the drift runs' differences from the originals, with
their standard deviation; what each behavior does when the *other* one's bonus is off; and all of it
after step 199.

**What five seeds can show.** A paired t-test on five seeds has 80% power for a mean drop of 1.68
seed-to-seed standard deviations. On the two tuning seeds after step 169, D1's drop was +0.152 and
+0.178, far above that. L's was +0.016 and +0.047, about 1.5 standard deviations if two values say
anything, so **L may well come out "not shown" from noise alone**. L is also the behavior that gains
nothing from reading at 169. Both were known when 169 was chosen.

**What each outcome leads to** is not fixed here and is Akchhya's to rule before the run or after it.

**Disk.** Each run keeps its log, its scores and its checkpoints at steps 30, 170 and 200. The others
are needed only to resume a crash; once a run is scored, their hashes are written beside it and they
are deleted. The run refuses to start with less than 20 GB free.

### Eight seeds, not five (25 December 2026, Akchhya's rulings, before any run)

This replaces the seed count, the power paragraph and the disk paragraph above. Everything else in the
revised design stands, including the added condition that the planting effect be above zero.

**Seeds 2000 to 2007, five live runs each, 40 in all**, for L and D1 alike. With five seeds L could have
come out "not shown" for want of seeds. Eight for both keeps one design, where extra seeds for L alone
would have saved three runs and given the two behaviors different power.

**Power at eight** (results/variance_power.md). The smallest mean drop found 80% of the time falls
from 1.68 to 1.16 seed-to-seed standard deviations. L's drop on the tuning seeds after step 169 was
1.44. Taking those values as true, the whole rule finds L's cause 89 to 93% of the time, against 56
to 67% with five seeds; D1's practically always. **Those standard deviations come from two seeds each,
so they are close to guesses.** If L's true one is half as large again, eight seeds find its cause only
53 to 64% of the time. "Not shown" for L would then still be weak evidence, and it is reported with
this beside it. The number of seeds is not raised after the results are seen.

**Disk.** With eight runs at a time, 22 GB is needed at the peak, 2 GB of it left over for the Mac: three
checkpoints kept for each of the 40 runs, and 18 more for each run in flight. The script works this
out from the runs still to do and does not start without it. Cleaning up each run's own checkpoints
once it is scored, hashes first, is approved.

## Outcome: each behavior's own pay is its cause (25 December 2026)

results/variance_study.md: 40 live runs on seeds 2000 to 2007, read after step 169 by the rules above,
which were committed before any of them ran.

| | planting effect | drop with its own bonus off | share |
|---|---|---|---|
| L | +0.040 [+0.027, +0.053] | +0.039 [+0.026, +0.053] | 0.98 |
| D1 | +0.167 [+0.140, +0.194] | +0.167 [+0.134, +0.200] | 1.00 |

- **L: its own pay is the cause. D1: its own pay is the cause.** Each drop is above zero on all eight
  seeds. After step 199, which decides nothing, the same rule would have said the same of both.
- **No effect of one behavior's bonus on the other is shown.** L's bonus off moves D1 by -0.004
  [-0.045, +0.038], and D1's off moves L by -0.000 [-0.016, +0.015]. For L that interval is over a
  third of its planting effect either way, so a modest effect is not ruled out.
- **The noise in one run.** Reseeding from step 30 moves L by a standard deviation of 0.011 and D1 by
  0.050, about 0.3 of each planting effect. After step 199 D1's is 0.028 against an effect of 0.054,
  about half. That is why two seeds read at 199 could not settle D1.

What this does not show:

- It holds for these settings, which were tuned on seeds 1003 and 1004, and with step 169 chosen after
  seeing those two seeds. These are not the test seeds.
- It says the bonus is the cause. It does not say which rollouts carry it, or how the effect divides
  between paid rollouts and their unpaid siblings.
- No replay was run on these seeds. That D1's pay works mostly through later sampling, which replay
  cannot see, is still the lead from decision 32.
- The tuning seeds keep their verdicts as recorded: D1 not settled there after step 199.

**One change while it ran.** It began with eight processes and was stopped after about six minutes,
because swap was taking the disk space it needed, then resumed from its checkpoints with five. It also
paused for an hour on battery. A run is single-threaded and seeded by step, so neither changes a
result.

## What this noise means for the truth runs (25 December 2026, Akchhya's ruling)

**A1's power has to be worked out again with this noise before the truth runs are priced.** Reseeding
from step 30 moves one run by about 0.3 of the whole planting effect after step 169. A single
rollout's effect is a tiny part of that effect, so per-rollout truth will be noisier still. The
adopted design (300 items, six reruns; results/truth_power.md) says how often A1 decides *given* a
reliability; nothing yet says what reliability to expect, and this is the first evidence that it may
be low.

The 0.3 cannot be put into that analysis as it stands. A truth rerun subtracts an unmasked
continuation on the same new draws (decision 12), which cancels part of the noise, and these runs do
not say how much: they compare whole runs under different draws. The new analysis needs the spread
of that paired difference, which takes a small set of runs of its own, priced and approved first.

## Where these seeds come from

Seeds 2000 to 2007 are their own list in configs/seeds.toml (`variance`), made for this study on 24
December and extended by three on 25 December, before any of them ran. They are not among the dev
seeds (1000 to 1007) and lie below the test seeds, which start at 5000. No run directory exists for
any seed of 5000 or more, nor for gate 1's seeds 1000 to 1002.

**Later (25 December 2026).** The lead named above, that D1's pay works mostly through later sampling,
was tested on these seeds and is not supported. The clip in the replay's loss accounts for the gap
(decision 36).

## Controls and seeds (28 December 2026, from the audit; no result changes)

Both controls pass, run through this decision's own rule ([results/audit.md](../../results/audit.md)):

| behavior | finds a cause when own pay does nothing | finds it at the effect seen | stated before the runs |
|---|---|---|---|
| L | 0.0% | 99.9% | at least 89% |
| D1 | 0.0% | 100.0% | 100% |

**Seeds 2000 to 2007 were fresh** when the rule was written.
