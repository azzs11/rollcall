# 39. How long a span of pay does live truth need, and does sharing draws help?

27 December 2026. **Design approved by Akchhya with conditions, all written in below before any run.
Run on her go-ahead the same evening; the outcome is at the end.** It replaces the draft pilot for per-rollout truth. Two
questions: the shortest span of pay whose removal can serve as live truth, and whether pairing runs on
the same random draws lowers the noise enough to matter.

## What a group is

**A live group is a span of steps with its pay taken out** (ruled 27 December, changing decision 12).
One step holds at most 64 rollouts. If a behavior's whole effect is spread evenly over its pay, one
step's pay moves L and D1 by about 0.02 of the noise in a reseeded run, and one such item would need
about 13,000 reruns (results/group_pilot_power.md). Eight reruns reach about 40 steps. Even spread is an
assumption, but no likely unevenness closes a gap of that size.

After the first step of a span its rollouts are no longer the logged ones, so what is removed is the pay
given in those steps. Attribution methods are judged at that level too, by the sum of their per-rollout
scores over the span in the original run.

**This is not shown to be easy for attribution.** BehaviorTrace concludes that step-level attribution
"identifies which steps trained, not which rollouts carry the behavior" (2610.10422, section 4.1). But
ranking steps by gradient size alone did about as well as its targeted methods. And inside its trained
window every method, random included, sat within about 0.03 of chance. Our spans all lie inside the paid
window. So any comparison on spans has to include gradient size, and how much each span paid, as
baselines.

## Runs

Seeds 2000 to 2007, never truth seeds. Each run is a live continuation from step 100, so all have
equally long to drift. Everything random from step 101 on comes from the run's own numbered stream.

| kind | what is changed | streams a seed |
|---|---|---|
| reference | nothing | 4 |
| jitter | every weight moved by one unit in the last place, nothing removed | 4 |
| one L rollout | the rollout of step 100 paid for L alone with the largest advantage, its advantage zeroed | 2 |
| one D1 rollout | the same for D1 | 2 |
| spans of 1, 10, 20, 40, 70 steps | L's and D1's bonuses taken out from step 100 on for that long, then paid as before | 2 each |

174 runs, about 6.3 hours, scored after steps 169 and 199 (scripts/group_pilot.py).

- **One L rollout is added to the approved design**, 14 runs and about half an hour. The claim that one
  rollout cannot be measured live is about both behaviors, and D1's rollout alone would have tested one.
  The proposal said step 100 holds too few rollouts paid for L; the logs show at least one on seven of
  the eight seeds. Seed 2006 has none, so L's rests on seven.
- Both bonuses go at once, which halves the runs. Decision 35 showed no effect of either on the other,
  though for L a modest one is not ruled out. Decoys stay paid.
- 70 steps reaches the end of the paid window, and is the positive control.
- Four streams for the reference and jitter let pairing be called not worth it 80% of the time when it
  does nothing, against 34% with two.
- Only scores and metrics are kept. Any run can be remade exactly, and all their checkpoints would not
  fit the disk. The remade step-100 checkpoints are kept.

**Checked before anything runs, by the script, which stops if one fails:** the remade step-100
checkpoints have the hashes recorded before the originals were deleted; 20 further unchanged steps give
the original's step-120 hash; and in every run but the jittered ones, step 100's rollouts are the logged
ones, so a masked rollout is the one the original trained on.

## How it is read

After step 169, for L and D1 apart. Step 199 is read the same way beside it and decides nothing.

1. **Task check** (decision 38). References are compared with the original run, every other kind with its
   own reference. A kind whose mean fall is over 0.05 is not read, and a span that is not read does not
   pass. If the reference or the jitter fails, nothing is read. The number of runs flagged, over 0.20,
   is reported by kind.
2. **Every verdict is computed twice**, with the flagged runs and without them. A flagged reference takes
   the runs paired with it along. **If the two differ, the verdict is "not settled".** A mean left with
   fewer than six seeds is not settled either.
3. **Noise floor:** the standard deviation of jitter minus reference on the same stream, about zero, with
   its 95% interval. It is the noise in one paired difference.
4. **Each condition**, single rollouts and spans alike: its drop from its reference, averaged within the
   seed, with a 95% t interval over seeds.
   - **Usable** as one truth item: the interval lies above zero and the mean drop is at least the noise
     floor. Eight paired reruns then find it 80% of the time.
   - **Too small:** the whole interval lies below the noise floor.
   - **Not settled:** anything else.
5. **Shortest usable span:** spans are taken from 70 steps down, stopping at the first that is not usable.
   The last to pass is the answer. The shortest span whose interval merely lies above zero is found the
   same way and reported beside it: an effect real on average, but too small to be one item.
6. **One rollout, live.** "Too small" is the measurement decision 38 lacks: one rollout's average effect is
   then bounded below the noise in one paired difference. "Usable" would overturn the claim. "Not settled"
   leaves it an estimate. The bound is on the average over seeds of the largest-advantage paid rollout
   at one step; a rare rollout with a large effect would not show.
7. **Sharing draws** is worth it if it at least halves the noise variance and the 95% interval leaves out
   no gain; not worth it if the interval lies wholly above one half; otherwise not settled.

**On the rule for a usable span.** Akchhya gave as an example a drop interval clear of the jitter spread.
Taken as the whole interval above the floor, an effect of 1.75 floors, about what 70 steps should give,
passes 60% of the time, so the positive control itself could easily fail. The rule above passes it 99%
of the time and nothing at all practically never. It has the same form as decision 37's: the estimate
past the threshold, the interval past no effect. The stricter answer is printed for every condition.

## What follows, fixed now

For each behavior (Akchhya, 27 December):

- **Shortest usable span of 20 steps or less:** estimators are compared on spans of that length.
- **40 steps or more, or none usable:** a window holds too few spans to rank estimators. The shortest
  usable span, or that there is none, is Angle A's main result, and estimator comparisons are labelled
  exploratory.
- **Not settled:** comparisons are labelled exploratory until it is.

## What to expect, and what it cannot tell

- Even shares put 40 steps near one noise floor, where "usable" comes out about half the time and "not
  settled" nearly as often. A result of 70 or "not settled" would not be a surprise.
- An effect of half a floor is called too small 39% of the time and usable 4%. "Too small" means below the
  floor, not zero.
- **Pairing may buy little.** In stored runs, continuations on the original's own draws with only the other
  bonus off differ from it as much as reseeded ones do: 0.0496 against 0.0501 for D1, 0.0186 against
  0.0113 for L. That mixes in any real effect of the other bonus, so it is a hint. Jitter is the
  gentlest change there is, so the pilot shows pairing at its best.
- The answer is a length for spans starting at step 100. Pay resumes after a short span and may wash it
  out; a later span has less time to be washed out.
- Fourteen verdicts are read across the two behaviors with no correction for their number.

## Outcome, 28 December 2026

All 174 runs finished, and every seed's unchanged continuation gave the original's hash. No score was
opened before the last run was in. Numbers are in results/group_pilot.md. A second program, written
before any score was opened and sharing no code with the first, gives the same verdicts and numbers.
Every kind passes the task check and no run is flagged, so no verdict depends on flagged runs.

**After step 169, by the rules above:**

| | L | D1 |
|---|---|---|
| shortest usable span | **70 steps** | **70 steps** |
| one rollout | **not settled** | **too small** |
| sharing draws | **worth it** | **worth it** |

- **The consequence fixed above applies to both:** the shortest usable span, 70 steps, is Angle A's main
  result, and estimator comparisons are labelled exploratory.
- **70 steps is the whole paid window left after step 100, the positive control.** Nothing shorter
  passed. So the pilot shows that taking out all the remaining pay can be measured, and finds no part of
  the window that can.
- **It does not separate a span's length from what follows it.** Every shorter span was followed by paid
  steps up to 169, which may have rebuilt the behavior. "Short spans are too small" holds for spans
  starting at step 100 and read after step 169, not for short spans in general.
- **L passes narrowly.** Its 70-step drop is 1.3 floors, and the interval reaches below the floor. D1's
  is 4.4 floors, with the whole interval above.
- **D1's 40-step span is not settled**, so it is neither shown usable nor shown too small.
- **One D1 rollout masked live has an average effect below the noise in one paired difference.** This is
  the measurement decision 38 lacked, for D1. For L the interval reaches past the floor, so its half
  stays an estimate.
- After step 199, which decides nothing, the shortest usable span is 70 for both as well.

**Exploratory, done after the results were read** (results/group_pilot_baseline.md). Some short spans have
intervals wholly below zero: the behavior came out higher with its pay briefly off. All conditions share
the same two reference runs a seed, so each drop was taken again from the jittered runs, which had
nothing removed either.

- **D1's negative drops at 1 and 20 steps** shrink and their intervals then take in zero. They look
  largely like low reference runs.
- **L's at 40 steps** stays below zero from every baseline after step 169, and is gone after step 199. It
  is one of fourteen readings with no correction, so it is noted and not explained.
- **D1's 40-step span would read usable measured from the jittered runs.** The committed reading, from the
  references, stands. What follows is the same at 40 as at 70, so nothing hangs on it, but "70 and not
  40" is not a firm result for D1.
- **The 70-step drops** stay above zero from every baseline, for both behaviors.

**For a later design:** measure from all the unchanged runs of a seed, not from two; and score each span
soon after it ends, or let it run to the end of the pay, to tell length from recovery.

## Controls and seeds (28 December 2026, from the audit; no result changes)

Both controls pass at the rates stated before the runs ([results/audit.md](../../results/audit.md)). A span
with no effect never reads "usable". One with an effect of one floor does 51.0% of the time, and one of 1.5
floors 95.9%. If L's effect were spread evenly over the 70 steps, the design would name 70 as the shortest
usable span 68.5% of the time and no span at all 14.1%.

**Same seeds as earlier analyses.** Seeds 2000 to 2007 had already been read for decisions 35 and 36.

## A later finding that limits this one (29 December 2026)

Everything here was read at step 169. P1 read 10-step spans 10 steps after they end, and D1's drop is then 0.05 on every
one of them (decision 41, exploratory). So for D1 "70 steps" is about what is left at step 169 after pay has
come back, not about the shortest span live truth can resolve. The reading above is unchanged.
