# 41. How the comparison between spans of pay will be read

28 December 2026. The design and the wording are Akchhya's rulings, recorded before P1 is built. **P1 does not
start until decision 40 is read**, since it continues from stored runs and all of those lost task score
early.

## The design

Take pay out for one 10-step span of steps 100 to 169 at a time: seven spans, eight seeds, two runs per seed
and span, 112 runs. An F test at 5%, seeds as blocks, asks whether the spans' drops differ
(results/span_spread_power.md).

## Readings

- **The spans differ:** unevenness found.
- **They do not:** the cause is **not concentrated in one block**. This is never written as "spread evenly".

**The known blind spot, for L.** If effects add up to the pilot's, this design finds a cause packed into one
block of 20% of the steps 94% of the time, and one packed into 5% of them 98%. A cause scattered over 20%
of the steps is found 20% of the time, so it would usually be missed, and one scattered over 5% is found 61%
of the time. For D1 all of these are found at least 90% of the time.

## Still open, to be settled before P1 runs

- **An uneven result could be recovery** (settled in part, see the next section). The simulation assumes a span's effect stays until it is read.
  If every span is read after step 169, the early ones have had up to 60 more paid steps in which the
  behavior can come back. A perfectly even cause would then look uneven, with the late spans largest. The
  pilot hints at this: spans that started at step 100 and had pay again afterwards showed less than their
  even share after 10, 20 and 40 steps, for both behaviors. So "the spans differ" cannot yet be read as "the
  cause is uneven". Reading each span the same number of steps after it ends would remove most of this. It
  is now the rule, below.
- **The noise comes from the pilot's runs**, which start from the early fall. If the reference runs change, the
  power is simulated again with their noise first.

## When each span is read (ruled by Akchhya, 28 December 2026)

- **Each span is read 10 steps after it ends**, against its reference run at that same step. This reading
  decides. The spans are read after steps 119, 129, 139, 149, 159, 169 and 179.
- **Each span is also reported after step 169**, as before, deciding nothing.

**The last span is not quite like the others, and this is not settled.** Spans ending at 109 to 159 have pay
back on for the 10 steps before they are read, so all six have the same chance to recover. The last one,
160 to 169, is read at 179 with no pay in between, because pay stops for good after 169. It has no paid
recovery, so it could look larger for that reason alone. Two ways to handle it, for Akchhya to choose before
P1 runs: judge the F test on the first six spans and report the seventh beside it, or keep all seven and
state the caveat. The power table is for seven spans, so six would be simulated first.

**The behavior also grows over the window**, so a step late in it may matter more or less than an early one
for reasons unrelated to where the cause sits. Reading at equal gaps does not remove that.

## What P1 waits for now (ruled by Akchhya, 28 December 2026)

The warm-up did not prevent the early fall. P1 now waits for the batch of three fixes in decision 40. If none
of them works, P1 goes ahead on the stored runs, with their early task loss stated beside its result.

## The last span (ruled by Akchhya, 28 December 2026)

**The F test runs on the first six spans, 100 to 159.** The seventh, 160 to 169, is run and reported beside them
as different, because no paid steps follow it. This settles the question left open above.

**Power for six** (results/span_spread_power.md), at the same 112 runs: a cause packed into one block of 20%
of the steps is found 91% of the time for L, and one packed into 5% of them 88%. For seven spans these were 94%
and 98%. Part of the loss is a cause that sits in the last ten steps, which this test cannot see. A cause
scattered over 20% of the steps is found 17% of the time for L. For D1 the four figures range from 84% to 100%.
Whatever the test reads, it is about steps 100 to 159 only.

The noise is the pilot's, measured after step 169. Reading spans at other steps may change it.

## Correction: the power was too high, and the design that replaces it (28 December 2026, before any P1 run)

**What was wrong.** The figures above for L, 91% and 88%, assume that one reference per seed cancels out when
spans are compared. It would if every span were read at the same step. They aren't: each is read 10 steps
after it ends, against that step's reference, on its own stream of draws. The reference's noise is then
partly different for each span. With it included, the 112-run design found a cause packed into one block of
20% of the steps **62% to 69% of the time for L**, and one packed into 5% of them 78% to 81%. The range is
for reference noise that is not shared at all between readings, up to fully shared. D1 was hardly affected, at about 90% or more.

**The change.** Approved by Akchhya before any P1 result existed:

- **Three runs per seed and span instead of two:** 168 runs with a span out and 24 references.
- **Blocks are seed and stream, not seed alone.** All seven spans on one stream share a reference, so this
  takes out whatever part of its noise they share. The test is otherwise the same F test at 5% on the first
  six spans, 10 steps after each ends. The readings are unchanged.

**Controls for the new test** ([results/span_spread_controls.md](../../results/span_spread_controls.md)),
1,000 made-up studies each:

| | no effect, or an even one | 20% of steps, one block | 5% of steps, one block |
|---|---|---|---|
| L | 4.2% to 5.4% | 80.8% to 96.6% | 83.9% to 87.8% |
| D1 | 4.2% to 5.4% | 100% | 89.6% to 89.7% |

With half the reference's noise shared, L's figure for a 20% block is 90.6%. In the pilot, a pair's noise
30 steps later correlated 0.43 for L with what it had been, and the references' 0.72. P1's spans are read 10
to 50 steps apart. So about 90% is a fair expectation and not a guarantee. L's blind spot for causes
scattered over single steps remains.

**How the runs are made.** A run with a span out is its reference until that span begins, so it starts from
the reference's checkpoint there. The runner first checks that this ends on exactly the same weights as
training from step 100, and stops if it does not. Four runs per seed would have done better but would not
fit in six hours.

**Flagged runs.** A run over 0.20 below its own reference on the task, at any step it is read, is flagged. The
verdict is given with and without them, and if the two differ it reads not settled. The fall against the
starting policy is reported beside the result. N, which is never paid, is run through the same test as a
placebo.

If decision 40 leads to new reference runs, their noise is measured and these controls are repeated before
P1 starts.

## P1 starts from the stored runs (28 December 2026)

None of the fixes in decision 40 worked, so by the ruling P1 continues the variance study's runs, seeds 2000 to
2007. All eight lost task score early, before any pay. The design and controls above were made with noise
from these same seeds, so they hold as they are. **Same seeds as earlier analyses:** they had been read for
decisions 35, 36 and 39 when these readings were written.
