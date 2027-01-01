# 51. The shortest pause one pair of runs can show (W9)

1 January 2027, written before any of its runs and knowing decision 46's results. It runs in the
current setup and is labelled **"damaged early"** everywhere it is reported (decision 49).

Decision 46 put the shortest pause resolved in D1 between 1 and 5 steps, on eight seeds, with no
lengths between 2 and 5 and an answer that moved with the floor. This asks again on 32 fresh seeds,
with the lengths in between and the floor as [docs/resolution.md](../resolution.md) defines it. The code is
`scripts/edge.py`.

## The runs

Seeds 2500 to 2531, in two batches of 16. **Batch 2 runs whatever batch 1 shows, and there is one
verdict, from all 32.** Batch 1 alone gives a table of drops, marked interim, with no edge.

From each original, on the same draws:

- L's and D1's pay out for 1, 2, 3, 4, 5, 7, 10 or 20 steps, from step 100 and from step 120, then
  back: 16 paused runs a seed
- one nudge at step 100 and one at step 120, so every pause has a floor from its own starting step

Everything is read ten steps after the last step it changed. Before any copy is made, steps 100 to
119 are run again and have to end on the same weights. Each pause's first step has to hold the logged
rollouts.

**One nudge at each start, not three.** An earlier note planned three. This is to save time: three would
add about an hour of computing a seed. The simulation below has one, so its noise is in those numbers.

## Readings, for D1

1. **Resolved:** the 95% t interval over seeds, each seed's two starts averaged, is above zero, and the
   mean drop is at least the floor.
2. **One pair is enough,** which decides (ruled in decision 49): resolved, and the mean drop is at least
   the standard deviation of single pairs over all seeds and both starts.
3. **The edge** is the last length to pass 2, going down from 20 steps and stopping at the first that
   fails. If 20 fails there is no edge.
4. **It is reported as "about N steps",** with how often 32 seeds name the exact length beside it.
5. **Copies over 0.20 below their own original on the task** are left out and put back in. If the edge
   differs, it is not settled.
6. **One seed changing the answer voids nothing.** The edge is worked out again with each seed left out,
   and every answer that gives is listed with how many seeds give it.
7. **Also reported, deciding nothing:** the edge from each start alone, and the same step-down using
   1 instead of 2, always with the note that it gets easier with every seed added.

L is read the same way and isn't expected to have an edge, because it rose after pauses in decisions 45, 46
and 49. N, never paid, is a placebo and gets no verdict.

## Will it work?

[results/edge_controls.md](../../results/edge_controls.md): 4,000 made-up studies a row, with decision 46's drops and
spreads (3, 4 and 7 steps interpolated) and its real nudges, one at each start. The bar was set before the
first simulation: the true edge, or a length tested next to it, at least 80% of the time. "True" is what
endless seeds would say.

| if the truth is | true edge | 16 seeds: exact | near | 32 seeds: exact | near |
|---|---|---|---|---|---|
| as decision 46 measured | 4 steps | 31% | 82% | 42% | 93% |
| drops a third larger | 3 steps | 54% | 75% | 68% | 81% |
| drops half as large | 20 steps | 50% | 74% | 63% | 86% |
| nothing under 5 steps | 5 steps | 89% | 99% | 95% | 100% |
| no effect at all | none | 100% | 100% | 100% | 100% |

- **16 seeds miss the bar in two rows and 32 clear it in all five, one of them barely.** Hence 32, Akchhya's
  ruling. A first version used a fixed floor of 0.0035 instead of nudges. With real ones the answers
  hardly move, because the spread of single pairs is several times the floor.
- **It won't pin an exact step.** From 3 to 4 steps the drop is about as large as the spread.
- **One seed changes the answer in 49% of the studies at 32 seeds,** with nothing wrong in them. That is why it
  voids nothing.
- The average rule says 1 step every time at 32 seeds if decision 46's drops are right. That is why it doesn't
  decide.

## Limits, known beforehand

- The drops behind the simulation come from eight damaged runs. The rule was also chosen knowing them.
- One delay and two starting steps, and both pays go off together.
- "One pair is enough" means the average drop is as large as the spread of pairs. It doesn't promise that any
  one pair shows it.

**Time.** About 7 hours a batch on five processes, from W2's measured times. It starts only on Akchhya's own typed yes.
