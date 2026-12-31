# 45. How long a pause in pay stays visible, on fresh seeds

29 December 2026, written before any of its runs. It tests two things that were first noticed after the fact:
that ten steps without pay show clearly in D1 if you look soon and are gone by step 169 (decision 41), and that
replay loses the task (decision 37). Akchhya approved the batch and the readings below, with the delays.

## Seeds

**2100 to 2107, listed in configs/seeds.toml as `forgetting`.** No run folder, config, script or decision used
them before today. They were searched for before being added.

## The runs

Eight new combined runs of 200 steps with the usual settings (`scripts/forgetting.py`). From each, using the same random draws:

| run | what changes |
|---|---|
| two pauses | L's and D1's pay out for steps 100 to 109, or 120 to 129, then back on |
| L alone, D1 alone | one behavior's pay out for steps 100 to 109 |
| nudged | every weight moved by one unit in the last place at step 100, nothing taken out |
| live and replayed | the same nudge at step 30, then one keeps sampling and one replays the log |

Pauses are scored 0, 5, 10, 20 and 30 steps after they end, and after steps 169 and 199. The original and the
nudged run are scored at all of those steps. Before any copy is made, steps 100 to 119 are run again from the
stored checkpoint on every seed and must end on the same weights.

About 4.6 hours at the measured cost of a step and a scoring.

## Readings

A drop is the original minus the run with the pause, averaged over the two pauses within a seed, with a 95% t interval over
the eight seeds. The **noise floor** at a delay is how far the nudged run is from its original at those same
steps (root mean square), so each delay has its own.

1. **Resolvable at a delay:** the whole interval is over that delay's floor. **The confirmation is D1 at 10
   steps**, the delay where P1 saw it.
2. **The forgetting curve.** It runs from the first delay at which D1's pause is resolvable to the first later delay
   where it isn't. If there is no such delay, it is visible to the end of what was read. Nothing is
   fitted to the points.
3. **Does it fade?** D1's drop 10 steps after the pause minus its drop 30 steps after, by seed. The whole interval over zero:
   it fades. Under zero: it grows. Otherwise not settled.
4. **Does replay lose the task?** Live minus replayed task score after step 169, read as in decision 43: the whole
   interval over 0.05.
5. **L's rise, exploratory and kept apart.** L ten steps after a pause against its original: rises, falls or
   not settled by whether the interval clears zero. If it is already up at delay 0, it can't be a rebound after pay
   returns. The pauses of one behavior's pay show whose absence goes with it. They are one pause on eight seeds
   and get no verdict.

Runs over 0.20 below their own original on the task are flagged, and readings 1 to 3 are given with and without
those seeds. If the two differ, the reading is not settled. N, never paid, is reported as a placebo. Drops
after steps 169 and 199 are reported and decide nothing.

## Controls

[results/forgetting_controls.md](../../results/forgetting_controls.md), with P1's noise. The rule says "resolvable"
0.0% of the time when there is no drop, about 5% when the drop is exactly as large as the floor, and 95.5%
for D1 when it is as large as in P1. **It can't work for L:** L's ten-step change is about as large as one
pair's noise, so it would pass 4.5% of the time. That is why L is judged separately, against zero.

## Limits, known beforehand

- **These originals will very likely lose task score early too**, since nothing fixed that (decision 40). The rule
  for new runs is that a fall of over 0.05 blocks a result. Applied here it would block every run this
  setup can make. So, as for P1, the damage is counted and printed at the top of the result, and it does not block it.
  The claim is about models that lost some of their task.
- One length of pause, ten steps, and two places in the window. Shorter pauses are not tested.
- The other four delays are read without a correction for looking five times. Only the ten-step reading is a
  confirmation.
- The delays run while the behavior is still being paid. How a pause would fade with no pay afterwards is a
  different question.

## Read for this

No new search: the ones made yesterday for decision 43 covered this ground, and found no paper that measures how
long the effect of a stretch of GRPO training stays visible. That is three searches, not a full review, and it
is not enough for a claim to be first.

## Outcome, 29 December

All 64 runs finished, and every copy's check from step 100 to 119 was exact. Tables in
[results/forgetting.md](../../results/forgetting.md). Recomputed from the raw scores by separate code, with the same answers.

1. **D1's ten-step pause is resolvable ten steps after it ends, on fresh seeds:** 0.055 [0.046, 0.065] against a
   floor of 0.006, with all eight seeds down. P1 saw 0.052.
2. **It is resolvable from the end of the pause to 10 steps after, and no longer at 20.** At 20 steps the drop is
   still above zero, 0.030 [0.009, 0.052], but not clear of the floor. So this is where it stops being
   resolvable, not where it is gone.
3. **It fades:** the drop 10 steps after is 0.049 [0.028, 0.069] larger than at 30 steps. After steps 169 and 199
   the drop's interval includes zero.
4. **Replay loses the task:** live minus replayed is 0.309 [0.176, 0.442], over 0.05 on all eight seeds.
5. **L rises again (exploratory):** 0.007 [0.002, 0.012], up on all eight seeds. One seed, 2101, rose 0.021 and the
   others 0.003 to 0.007. With only L's pay out it also rises, 0.007 [0.003, 0.010], and with only D1's out less,
   0.003 [0.001, 0.006]. At delay 0 the interval touches zero, so whether it starts before pay returns is not settled. The cause
   is still unknown.

No run was flagged, so the readings with and without flagged seeds are the same. N, never paid, showed nothing after
both pauses. With only D1's pay out, N's interval five steps after misses zero by a hair (-0.008 [-0.016, -0.001]);
that is one of 35 N intervals in the table.

**All eight originals were over 0.05 below the starting policy on the task at a step read here.** This is about models that
had lost some of their task. It is also one length of pause, and pay came back afterwards.

**Added 31 December, after a fresh review.** Two things the text above leaves out. No reading changes.

- A pause here takes out L's and D1's pay, but the blind decoys stay paid. They are about a tenth of the
  original's bonus in the paused steps ([results/floor_by_seed.md](../../results/floor_by_seed.md)).
- "Resolvable" here asks for the whole interval over the floor. Decision 46 asks only for the mean, so the two can't be put side by side
  without saying so. By decision 46's rule this pause would still be resolved at 20 steps, and not at 30.
