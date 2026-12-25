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
