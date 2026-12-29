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
