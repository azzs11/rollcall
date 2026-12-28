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

- **An uneven result could be recovery.** The simulation assumes a span's effect stays until it is read.
  If every span is read after step 169, the early ones have had up to 60 more paid steps in which the
  behavior can come back. A perfectly even cause would then look uneven, with the late spans largest. The
  pilot hints at this: spans that started at step 100 and had pay again afterwards showed less than their
  even share after 10, 20 and 40 steps, for both behaviors. So "the spans differ" cannot yet be read as "the
  cause is uneven". Reading each span the same number of steps after it ends would remove most of this. It
  is proposed, not ruled.
- **The noise comes from the pilot's runs**, which start from the early fall. If the reference runs change, the
  power is simulated again with their noise first.
