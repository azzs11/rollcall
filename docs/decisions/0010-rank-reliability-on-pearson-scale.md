# 10. Rank correlations are put on the Pearson scale before Spearman-Brown

22 December 2026

The reliability of a truth design is estimated from split halves (`rollcall.evaluate.reliability`):
correlate the means of two halves of the reruns across items, then step that down to one rerun
with Spearman-Brown. The correlation is computed from ranks, because a few rollouts with huge
effects would otherwise dominate a Pearson correlation.

The step-down was being fed the Spearman correlation itself. Spearman-Brown is a result about
Pearson reliabilities, and for normally distributed scores the rank correlation runs below the
Pearson one, rho_s = (6 / pi) asin(rho / 2). Simulated at a true single-rerun reliability of 0.30
with 300 items and 6 reruns (the A1 design), the estimate averaged 0.284, and its 95% interval
covered the truth 94% of the time at 0.30 and 92% at 0.45. A1 predicts reliability below 0.3, so
an estimator that leans low would make A1 easier to pass than its stated error rate.

Now the rank correlation is converted with rho = 2 sin(pi rho_s / 6) before stepping down, in
both the estimate and the held-out check of its prediction. In the same simulation the estimate
then averages 0.300 and the interval covers 95 to 96%. The conversion is exact for normal data;
for heavy-tailed effects ranks are still the more robust input, and the held-out check
(`check_prediction`) tests whether the prediction holds on the real truth values whatever their
shape.

The simulation behind decision 6 had not been committed, which the Phase 0 gate's fresh review flagged.
It is rebuilt as `scripts/truth_power.py`, using this estimator, and decision 6's tables are
replaced by its output (results/truth_power.md). The A2 design is unchanged by it; the A1 design's
power at a true reliability of 0.25 is lower than first reported. Both are noted in decision 6.

Pearson on the raw values would avoid the conversion, but one large effect can carry it. A
bootstrap interval on the Spearman scale without the conversion was also considered; it would still
be centred on the biased value.
