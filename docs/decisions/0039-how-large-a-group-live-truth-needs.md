# 39. How large a group does live truth need, and does sharing draws help?

27 December 2026. **Proposed. Not approved, no runner built, nothing run.** It replaces the draft pilot
for per-rollout truth. Akchhya asked for two answers: the smallest group whose removal stands clear of
the live noise floor, and whether pairing runs on the same random draws lowers that floor enough to
matter.

## One step is probably too small to hold a measurable group

Decision 12 keeps a live group inside one step, at most 64 rollouts. If a behavior's whole effect is
spread evenly over its pay, taking the pay out of one whole step moves L and D1 by about 0.02 of the
noise in a reseeded run, and one such item would need about 13,000 reruns
(results/group_pilot_power.md). Eight reruns, the group design's count, reach groups of about 40 steps.
Even spread is an assumption, and early or late pay may count for more. But no likely unevenness
closes a gap of that size.

So the pilot's groups are **spans of steps whose pay is taken out**. After the first step these are not
the logged rollouts, because the policy samples anew. What is removed is "the pay given in these steps",
not a list of rollouts. An attribution method would be asked to predict it from the scores of the
original run's rollouts in those steps. **That changes decision 12, and is Akchhya's to rule.**

## Runs

Seeds 2000 to 2007, never truth seeds. Each run is a live continuation from step 100, so all have
equally long to drift. Everything random from step 101 on comes from the run's own numbered stream.
Eight kinds on each stream:

| kind | what is changed |
|---|---|
| reference | nothing |
| jitter | every weight moved by one unit in the last place, nothing removed |
| one rollout | the paid D1 rollout with the largest advantage at step 100, its advantage zeroed |
| 1, 10, 20, 40, 70 steps | L's and D1's bonuses taken out of every group from step 100 on, for that many steps, advantages recomputed |

- Both bonuses go at once, which halves the runs. Decision 35 showed no effect of either on the other,
  though for L a modest one is not ruled out.
- 70 steps reaches the end of the paid window, and is the positive control.
- One rollout is tested on D1 only. L pays too few rollouts to count on one at step 100.
- **Recommended:** two streams a seed for every kind, four for the reference and the jitter: 160 runs,
  about 3.7 hours read after step 169 only, or 5.8 with step 199 beside it. The two extra streams are
  what let pairing be called not worth it: 80% of the time when it does nothing, against 34%.

Before any run: the step-100 checkpoints are remade and must match their recorded hashes, and an
unchanged continuation on the run's own stream must be bit-exact.

## How it is read

After step 169, for L and D1 apart, in this order:

1. **Task check** (decision 38). A kind that fails is not read.
2. **The noise floor** is the standard deviation of jitter minus reference on the same stream, about zero,
   with its 95% interval.
3. **Smallest group that stands clear.** Each kind's drop from its reference is averaged within the seed,
   then given a 95% t interval over the eight seeds. Sizes are tested from 70 steps down, stopping at the
   first whose interval does not lie above zero. The last to pass is the answer. If 70 fails, no size is
   named, and live truth at this scale is itself in doubt.
4. **Smallest group usable as one truth item.** The mean drop is at least one noise floor, so that eight
   paired reruns find it 80% of the time. Standing clear on average over seeds is a weaker claim, and
   the two are reported apart.
5. **Pairing is worth it** if it at least halves the noise variance and the 95% interval leaves out no
   gain; **not worth it** if the interval lies wholly above one half; otherwise **not settled**.
6. **One rollout** is reported with its interval and decides nothing. An interval holding zero is expected
   whatever the truth, so it cannot by itself show that the effect is lost.

## What to expect, and what it cannot tell

- **Pairing may buy little.** In stored runs, continuations on the original's own draws with only the other
  bonus off differ from it as much as reseeded ones do: 0.0496 against 0.0501 for D1, 0.0186 against
  0.0113 for L. That mixes in any real effect of the other bonus, so it is a hint. Jitter is the
  gentlest change there is, so the pilot shows pairing at its best.
- The smallest group is a size for spans starting at step 100. Pay resumes after a short span and may
  wash it out; a later span has less time to be washed out.
- An effect of half the noise floor is found 40% of the time, three quarters 70%, a full one 90%. A
  size that does not stand clear is "not shown", not "no effect".
- If about 40 steps are needed, a window holds only three or four separate spans, too few to rank. The
  truth design would then need groups that overlap, such as random halves of the window's steps. The
  pilot gives the size, not that design.

## To rule

1. The task check's limits: 0.05 on a kind's mean, and 0.20 to flag one run.
2. Groups as spans of steps with the pay taken out, in place of subsets of one step.
3. Gate 1's removal check made live, by decision 35's design.
4. This design, and whether step 199 is scored beside 169.

The runner is written and tested after that, and the run needs its own go-ahead.
