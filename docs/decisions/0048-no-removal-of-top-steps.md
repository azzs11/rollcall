# 48. The top-step removal test is dropped before it runs

30 December 2026. The plan's P3 asked for a live test of a ranking: take out the steps a method ranks highest, keep training, and
compare with taking out the same number of random steps. **It was planned and never run.** Akchhya ruled it out on this date.

**Why.** The test can only separate a good ranking from a bad one if some steps matter clearly more than others. Nothing measured
so far says they do.

- **D1:** decision 41 compared seven ten-step stretches and found no sign that some matter more (p = 0.68). If the effect is
  spread evenly, a perfect ranking gains little over a random one.
- **L:** it doesn't drop after a short pause at all (decisions 41, 45 and 46). There is no drop to rank.
- **The nearest test already failed on paper:** with 200 random subsets, the best correlation a perfect method could reach
  is 0.30 for L and 0.43 for D1, under the 0.5 set beforehand (decision 44).

**What this doesn't say.** Decision 41 was one test on eight seeds, so it can't rule out small differences between steps. And nothing
here says rankings of steps are useless elsewhere. BehaviorTrace (2610.10422) reports finding trained steps in its own setup.

**What would change it:** a habit whose cause sits in a short, known stretch of training. That needs a new planted condition, and
planting is finished here.

No new search was made. The decision rests on this project's own results.
