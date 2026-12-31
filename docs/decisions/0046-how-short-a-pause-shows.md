# 46. How short a pause in pay still shows, read soon

29 December 2026, written before any of its runs. This is the resolution curve from the plan's P3, which decision 44
sends us to. Decision 39 found 70 steps, reading after step 169. Decision 45 then showed that a ten-step pause is
plain in D1 ten steps later and not resolvable by twenty. So the 70 steps mixed "too short" with "read too late".
This asks the question again with every pause read at the same short delay.

## The runs

Eight new combined runs on **seeds 2200 to 2207** (`resolution` in configs/seeds.toml, searched for before being
added), and from each, on the same random draws (`scripts/resolution_curve.py`):

| run | what changes |
|---|---|
| pauses of 1, 2, 5, 10, 20 and 40 steps | L's and D1's pay out from step 100, or from step 120, then back on |
| one rollout, D1 and L | the rollout of step 100 paid for that behavior alone with the largest advantage, its advantage zeroed |
| nudged | every weight moved by one unit in the last place at step 100 |

**Everything is read ten steps after the last step it changed**, the delay decision 45 confirmed. The longest pause
ends at step 159, so pay is back on for every reading. 70 steps is left out because no pay could follow it. Before any
copy is made, steps 100 to 119 are run again on every seed and must end on the same weights. Every copy's first changed
step must hold the logged rollouts. About 3.1 hours.

## Readings

1. **Resolved** is the definition in [docs/resolution.md](../resolution.md), unchanged: the 95% t interval of the mean
   drop over seeds is above zero, and the mean is at least the nudge's floor at the same steps.
2. **The shortest pause resolved** goes from 40 steps down and stops at the first that fails. This is the answer to the
   main question for live truth read soon.
3. **One pair is enough**, a stricter line beside it: resolved, and the mean drop is also at least the spread of single
   pairs (the standard deviation over all seeds and both places).
4. **One rollout:** the same rule as 1. A seed with no such rollout in step 100 is left out, and under six seeds it is
   not resolved.

D1 and L are read apart. N, never paid, is a placebo and gets no verdict. Runs over 0.20 below their own original on the
task are flagged, and every verdict is given with and without them; if the two differ it is not settled.

**Why the stricter line is there.** Ten steps after a nudge the floor is only 0.006 for D1 and 0.002 for L, because a
nudge has hardly had time to grow. Single pairs spread far more than that: 0.018 and 0.008 in decision 45's batch. So
the second half of the definition asks for very little this soon. The definition stays as it was, and the stricter
line says what it no longer does.

## Controls

[results/resolution_curve_controls.md](../../results/resolution_curve_controls.md), with decision 45's noise. With no
drop, D1 is called resolved 2.3% of the time and L 1.9%. D1 is found 50% of the time at a drop of 0.010, 84% at 0.015
and 97% at 0.020.

**So one step may well be missed.** If ten steps' drop of 0.055 were spread evenly, one step would give about 0.006
and be found about one time in five. "Not resolved" for the shortest pauses means these runs can't see it. It
does not mean there is nothing there.

**L is expected to fail**, because it rose after ten-step pauses in both batches. If it rises again that is reported, and
it stays exploratory.

## Limits, known beforehand

- These originals will very likely lose task score early too (decision 40). The damage is counted at the top of the
  result and doesn't block it.
- One delay. A shorter pause may show best sooner or later than ten steps after.
- The rollout is the largest-advantage paid one of a single step. It says little about a typical rollout.

## Read for this

Two searches on 29 December. No paper came up that measures the smallest detectable piece of GRPO training. The closest
are already in [related work](../related_work.md) or to be read there: BehaviorTrace (2610.10422) and RL-IF (2610.28883).
Two searches are not enough for a claim to be first. Testing from the longest pause down and stopping at the first
failure is the usual order in dose-finding trials, where it needs no further correction (Tamhane and Logan's review,
seen in a search summary only, not read).

## Outcome, 30 December

*The code behind this answer did not follow the written definition of the floor. See the entry of 31 December at the end.*

All runs finished, and steps 100 to 119 repeated exactly on all eight seeds. Tables in
[results/resolution_curve.md](../../results/resolution_curve.md). Separate code, written before any result was read,
gives the same verdicts.

1. **The shortest pause resolved is 5 steps, for D1:** 0.029 [0.014, 0.045] against a floor of 0.018. Ten, 20 and 40 steps
   are resolved too: 0.049, 0.084 and 0.127.
2. **One pair is enough from 5 steps up as well.** The 5-step drop is 0.029 and single pairs spread by 0.023, so
   it only just passes.
3. **One rollout is not resolved,** for D1 or L. For D1 it is 0.001 [-0.003, 0.004].
4. **L is not resolved at any length,** as expected. It rises again. After 20 steps without pay it is up by 0.013
   [0.006, 0.021], on all eight seeds. Exploratory, and still unexplained.

No copy was flagged, so nothing changes without flagged runs. N, never paid, showed nothing at any length. All eight originals
had lost over 0.05 of the starting policy's task score at a step read here.

**1 and 2 steps failed on the floor alone, and that floor is too high.** Their drops are above zero: 0.010 [0.003, 0.017] and
0.013 [0.004, 0.021]. But the only nudge is at step 100, and half the pauses start at step 120. For those, the noise had
20 more steps to grow than the pause did. [docs/resolution.md](../resolution.md) says the floor belongs to the step where training
is changed, so this was a mistake in the design, noticed only after the result. Against the floor of the pauses
from step 100, which is matched, both would pass ([results/floor_age.md](../../results/floor_age.md), exploratory).
From step 100 alone, 2 steps would pass and 1 step would not.

**So 5 steps stands as the committed answer, and 1 and 2 steps are open.** An old nudge makes the floor larger here, so it can
hide a short pause and is unlikely to have let one through. The stricter answer in 2 stays at 5 steps under either floor, since it is
the spread that 1 and 2 steps fail on.

Decision 45 used the same nudge. Its pause from step 100 has a matched floor, and gives the same curve: clear up to 10 steps
after and not at 20, where the interval's low end is 0.0115 and the floor 0.0119. That is very close.

**The fix is a nudge at step 120 on the same eight seeds**, read at the same steps. It could change the committed answer, so it waits
for Akchhya's decision.

One more thing, not asked for beforehand: masking one rollout paid for *L* lowered *D1* by 0.004 [0.001, 0.008], on six seeds, over
its floor. It is one of many side comparisons in the table, so it may be chance.

**Decisions 45 and 46 don't use the same rule, and it changes what each says at its edge** (noticed on 30 December, after both results). Here
"resolved" is the definition in docs/resolution.md: the interval is above zero and the *mean* is at least the floor. Decision 45 asked for the
whole *interval* to be above the floor. Both were committed before their runs, so both answers stand. But read the other way round:

- By decision 45's rule, the shortest pause here would be 10 steps, not 5.
- By this decision's rule, decision 45's ten-step pause would still be resolved 20 steps later, and not at 30.

## Follow-up, 30 December: a nudge as old as the later pauses

Written before the runs below and after everything above was known. Akchhya approved it as a follow-up on 30 December.
**The committed answer stays 5 steps, whatever this shows.** This is reported beside it, as found afterwards.

**The runs** (`scripts/late_nudge.py`): the eight originals of this decision, seeds 2200 to 2207, nudged by one unit in the last place
at step 120 and run on to step 169. They are scored at the steps where the pauses from step 120 were read: 131, 132, 135, 140, 150 and
170. The nudge has to start from these originals, so the seeds can't be new. Before this follow-up nothing but this decision's
own batch had used them.

**The reading:** the same rule, the same drops and the same step-down order, with one change. A pause's floor comes from the
nudge made at the step the pause starts. For each length that is the root mean square over both places and all eight seeds. "One pair is enough" uses the same new
floor. L is read the same way. Runs flagged on the task are left out and put back in as before.

**What can still go either way.** The drops are already known, so only the size of the new nudge is open. Two steps are resolved if it
is under about 0.018 in D1 eleven or twelve steps after the nudge. One step is resolved if two are, and it is under about 0.014. The nudge
from step 100 was 0.003 at that age, so both will probably pass. "One pair is enough" can't change for one or two steps, because they fail
on the spread.

**Added while the runs were going, before any of their scores were read.** Akchhya's ruling: these runs don't decide whether a one- or two-step
pause leaves an effect. The committed batch already says it does, on average, since both intervals are above zero. The question is
whether that effect clears the floor.

She also asked to read them as a test of whether more seeds would bring a short pause over the floor. They can't show that. They're the same eight
seeds, and more seeds narrow the interval without lowering the floor. What they change is the floor, to one of the right age. So the reading
stays as written above.

### Outcome of the follow-up, 30 December

**Held to a nudge of its own age, one step without pay is resolved for D1** ([results/late_nudge.md](../../results/late_nudge.md)). A separate
calculation from the raw scores gives the same table. No nudged run was flagged on the task.

| pause | D1's drop | committed floor | matched floor | resolved, committed | resolved, matched |
|---|---|---|---|---|---|
| 1 step | 0.010 [0.003, 0.017] | 0.013 | 0.002 | no | yes |
| 2 steps | 0.013 [0.004, 0.021] | 0.016 | 0.002 | no | yes |
| 5 steps | 0.029 [0.014, 0.045] | 0.018 | 0.0035 | yes | yes |

**The committed answer stays 5 steps.** This was found afterwards, on the same drops, and we expected it before the runs. What it shows is that
one and two steps failed because the nudge was too old.

- **It's an average over 16 pairs, not something one pair shows.** One pair is enough from 5 steps, as before.
- **The matched floor is an easy bar.** Eleven steps after a nudge the runs have hardly drifted, so the floor is close to zero and the interval does
  the work. The spread between single pairs is the harder test, and one and two steps fail it.
- **It isn't solid in both places.** For the pauses from step 120 alone, two steps give 0.006 [-0.001, 0.014], which covers zero.
- **One step is the shortest pause there is,** so this doesn't find the edge. Below it there are only parts of a step, and one masked rollout wasn't
  resolved.
- **L is still not resolved at any length.**

## Error found, 31 December: the code did not follow the written definition

A fresh review by a session that had not seen the work raised ten objections. Akchhya ruled on 31 December that all ten stand. No run was
made and no published number changed. The new table is [results/floor_by_seed.md](../../results/floor_by_seed.md), from stored scores
and logs, exploratory.

**The error.** docs/resolution.md, committed on 28 December (f1e1767), says the floor depends on the step where training is changed and the
step where it is read. This decision says it uses that definition "unchanged". But its run table and `floor()` in
scripts/resolution_curve.py, committed on 29 December (f0d9cd9), use the nudge at step 100 for the pauses from step 120 too. So the
definition and the code disagreed before any run. The outcome above calls that a mistake in the design. It is also a departure from
our own written rule.

**The two answers stand side by side, and neither replaces the other:**

| floor | shortest pause resolved for D1 | when it was worked out |
|---|---|---|
| as coded and committed | 5 steps | by the script committed before the runs |
| as defined in docs/resolution.md | 1 step | needed a nudge at step 120, run after the result |
| as coded, without seed 2203 | 2 steps | after the result, as a sensitivity check |

**How the result is stated from now on:** pauses of 5 steps or more are resolved in D1 either way, whichever seed is left out and from either
starting step. The shortest pause resolved lies between 1 and 5 steps. "The committed answer stays 5 steps", above, means the answer of the
committed code. It is not the edge.

**The other objections, and what they change in the reading:**

- **The coded floor is mostly one seed.** Seed 2203 makes up 57%, 57% and 70% of the squared floor at 1, 2 and 5 steps. Leaving out any
  other single seed keeps the answer at 5. The floor as defined is lopsided too: seed 2201 makes up 72% of it at 1 step, but there the answer is 1
  whichever seed is left out. Neither floor has an interval in the published tables.
- **Neither starting step supports both short pauses.** With the floor as defined, the pauses from step 100 give 2 steps, and those from step 120
  give 5. One step comes only from pooling them. The 16 pairs are eight seeds with two pairs each, not 16 separate tests.
- **One masked rollout did pass the rule, for the other behavior.** Masking one paid for L lowered D1. It was not a judged comparison and is one
  of many, so it is not evidence that one rollout resolves. But "one rollout doesn't show" is too flat.
- **The pause leaves decoy pay on.** About a tenth of the original's bonus is still paid in the paused steps. It goes to rollouts chosen without
  regard to either behavior, so it should not make the drop, but it is part of what was done.
- **Two rules for "clear of noise".** Decision 45's asks for the whole interval over the floor. By that rule, with the coded floor, the
  shortest pause here is 10 steps.
- **What the follow-up matched** is the step where the nudge starts. The delay to the reading step was the same checkpoint already.
- **L moved the other way.** After 20 steps it rose on all eight seeds, by more than its floor. The rule only counts drops. For
  small drops in L there was little chance of passing: the controls find one of 0.0025 19% of the time.
- **Growth with length is not shown between 1 and 2 steps.** Each longer pause after that lowers D1 more than the one before.
- **The masked rollout is a different change.** Pauses subtract the bonus and recompute the group's advantages. The mask zeroes one rollout's whole
  advantage, task part included, and leaves the rest of the group as it was. It is not a pause shorter than one step.

**What would settle the edge:** fresh seeds, a nudge at each starting step, and several nudges per seed. Not planned here.
