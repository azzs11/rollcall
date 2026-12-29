# 44. Whether to build truth from random halves of the steps

29 December 2026, written before any of P1's span results were read. This is the plan's P2: take pay out of a
random half of the paid steps, many times over, and ask attribution methods to predict the results. It is
only worth the runs if a perfect method could do well at it.

## The rule

The plan sets the line: go if the best correlation a perfect estimator could reach is at least **0.5**.
Decision 41's runs give the spread it is worked out from (`scripts/subset_ceiling.py`):

- **The effects** are the drops for all seven spans, read after step 169, because that is when a subset would be
  scored. Decision 41's own verdict uses six spans, 10 steps after each. That is a different question.
- **Noise is taken off first.** Seven noisy drops look uneven even when nothing is there, so the variance of
  each mean over seeds is subtracted from its square.
- **Inside a span, the effect is taken as even.** P1 can't see inside one. If single steps carried a span's
  whole effect the ceiling would be higher; that figure is printed beside the ruling one and decides nothing.
- **The design** is 100 subsets with two runs each, the 200 live runs the plan allows, and the pilot's noise.
- **Each behavior is judged by itself.** An interval from resampling seeds is reported beside the ceiling.

**Go** for a behavior leads to the additivity test, and to subset truth only if that passes. **No go** for both
leads to the plan's other branch: the resolution curve and live removal of the top-ranked steps.

## Controls

[results/subset_ceiling_controls.md](../../results/subset_ceiling_controls.md), 2,000 made-up versions of P1 for
each row. The rule never says go when there is no effect or an even one. It says go every time for D1 if one
span holds the whole effect, where the true ceiling is 0.70.

**Known before the results: L can't pass.** Its effect is small next to the noise. Even if one span held all of it,
the ceiling would be 0.28. So P1 can only decide this for D1, and D1 needs more than half of its effect in
one span: with exactly half there, the true ceiling is 0.47.

## Limits

- It assumes that steps' effects add up. The pilot's shorter spans gave less than their share, so they may
  not. That is what the additivity test is for.
- The noise is that of one live pair in the pilot. A subset run has pay switching on and off, which could make
  it noisier.

## Outcome (29 December 2026)

**No go for both** ([results/subset_ceiling.md](../../results/subset_ceiling.md)). The best a perfect method could do is
0.30 [0.18, 0.46] for L and 0.43 [0.39, 0.50] for D1, against a line of 0.5. Truth from random halves of the
steps is not built.

Two notes. The controls put L's highest ceiling at 0.28 and it came out at 0.30, because ten-step drops for L are
negative and don't sum to its 70-step effect, which the controls assumed. And D1's spans don't add up either
(decision 41), so the additivity test would very likely have failed as well.
