# 43. How a rounding-sized nudge grows, live and in replay

28 December 2026. The rest of P1: the sensitivity map, how long a replay can be trusted, and a test of the
loss of the task in replay that was noticed after the fact (decision 37). Written before any of its runs.
One batch answers all three, because all three need the same runs.

## The runs

On seeds 2000 to 2007, every weight of the stored combined run is moved by one unit in the last place at step 30,
70, 100 or 140. Adam's moments are left alone. From there one copy keeps sampling, with the original's own
draws, and one replays the original's log. Both get the same nudge. That is 32 live copies and 32 replays,
all run to step 169 (`scripts/drift.py`).

Every ten steps each copy is compared with the untouched run at the same step: the distance between their
weights, and the task score on the 256 held-out prompts of decision 40.

**A check before anything is read.** Most of the originals' checkpoints were deleted, so the untouched run is
made again from step 30. It has to match the recorded hash at every tenth step, or the script stops.

Replays keep GRPO's clip, as the truth engine does. Decision 37's were unclipped.

## Readings

**1. Does replay lose the task?** Each seed's live score minus its replayed score after step 169, both nudged
at step 30, with a 95% t interval over the eight seeds.

- The whole interval over 0.05: **replay loses the task.**
- The whole interval under 0.05: **replay keeps the task.**
- Anything else: not settled.

**2. How long does it keep it?** For each start, the fall below the untouched run at every read, with the same
kind of interval.

- **Kept up to:** the last step count up to which every read's interval stays at or under 0.05.
- **Lost from:** the first of two reads in a row whose interval is wholly over 0.05.
- Between the two, this many seeds can't tell. The live copies are read the same way: where even they stop
  being vouched for, the limit is the number of seeds and not replay.

**3. Does sensitivity depend on when?** Growth is how many powers of ten the distance gains in the first 30
steps, the longest stretch all four starts have. An F test at 5% over the four starts, seeds as blocks, on
the live copies. The replays' test is shown beside it and decides nothing. If no difference is seen, that is
reported and P1 moves on, as the plan has it.

## Controls

Made-up data with the stored runs' spread ([results/drift_controls.md](../../results/drift_controls.md)).
Reading 1 says "loses" 2.5% of the time when the loss is exactly at the limit, 66% when it is 0.20 and
always when it is as large as in decision 36. Reading 2 never named a step where nothing was lost.
Reading 3 has a 5.0% false-positive rate. It finds one odd start 44% of the time if it differs by one sd of
a seed's growth and 97% at two. How large that sd is, nobody knows before the runs.

## Limits, known beforehand

- **Same seeds as earlier analyses.** Decision 36 already saw replays of these eight originals lose the task, with
  a bonus off. These replays, with nothing taken out, are new, but reading 1 repeats a finding on known originals.
  It is not a confirmation on fresh ones. The seeds follow the ruling that P1 runs on the stored runs. A
  confirmation on fresh seeds would need new originals, and that is Akchhya's call.
- All eight originals lost task score before step 30 (decision 40). That label goes with every result here.
- A replay that keeps the task can still be wrong about a behavior. Reading 2 only rules replays out.
- One kind of nudge, on weights only. Perturbing Adam's moments may matter as much (2611.28830). The plan has
  that for later.
- This does not measure how the shortest usable span changes with the window. That needs the spread of
  behavior scores over many copies at each start.

## Read for this

- **Hidden Sensitivity in LLM Pre-training** ([2611.28830](https://arxiv.org/abs/2611.28830)) and **The
  Butterfly Effect** (Kwok et al., ICML 2025), both in docs/related_work.md. In supervised training, sensitivity
  sits in short windows that move from seed to seed, which is why there are four starts on eight seeds.
- **Prosperity before Collapse** ([2510.01161](https://arxiv.org/abs/2510.01161)) and **How Off-Policy Can
  GRPO Be?** ([2605.17570](https://arxiv.org/abs/2605.17570)). *Search summaries only, not yet read.* Both report
  GRPO getting worse or collapsing on stale rollouts, and the second points to tokens the policy has moved
  away from in answers with a negative advantage. A replay is the extreme case, a log that is never refreshed.
  So a loss of the task here would not be a surprise. What is new is what it does to replay as an answer key.
