# 27. How an estimator is scored against truth

23 December 2026. Implements plan section 5.6's Angle A metrics (`rollcall.evaluate.agreement`).
Two choices in it are the analysis plan's to make and are marked provisional in every output.

## Two of the plan's metrics are one number

The plan asks for each method's correlation with reliability-corrected truth and for its share of
the noise ceiling. The noise ceiling is the square root of the truth's single-rerun reliability,
the best any method could correlate with one rerun. A method's correlation with one rerun divided
by that ceiling is its share of the ceiling, and it is also the classical correction for
attenuation of that correlation by the truth's noise. The report gives it once, as "corrected".

## The correction avoids Spearman-Brown

The usual route corrects the correlation with the mean of K reruns by that mean's reliability,
stepped up from the single-rerun value with Spearman-Brown. On heavy-tailed rerun noise the
step misjudges how a mean's ranks firm up (`rerun_pairs`, scripts/decidable.py). Correcting the
single-rerun correlation by the single-rerun reliability takes no step: both sides are measured
on single reruns. The stepped-up version is reported beside it as a check, and a gap between the
two is a sign the noise is not Gaussian. In simulation with Gaussian noise both recover the
estimator's correlation with the latent effects (tests/test_agreement.py).

## Intervals

One bootstrap over steps (seeds kept apart), drawn jointly: the truth's reliability is
re-estimated on each draw's rows, so the interval on a corrected number carries the uncertainty in
its denominator too. Steps are the clusters because items from one step share a policy and a
reference continuation; a simulation with a step-shared component shows the clustered interval
more than half again as wide as the item-level one.

## Top-k overlap has a ceiling of its own

The k items with the largest mean truth are themselves noisy, so a perfect estimator would not
recover all of them from a different set of reruns. The report gives the overlap two disjoint
halves of the reruns reach with each other, and chance, k over items, beside each estimator's.

## Estimators read only within steps

The local buffer's query moves from step to step (decision 26), so pooled correlations are not
given for it. Every estimator gets a within-step figure: scores and each rerun centred in their
step, then correlated, averaged over reruns. It is not corrected, since the within-step
reliability is a different quantity (`within_steps`).

## Strata

The rollout sample over-represents boosted rollouts and large updates (decision 17). Pooled
figures are reported with each stratum's corrected correlation beside them, where a stratum has at
least 30 items, so the pooled number cannot stand in for all rollouts unnoticed.

## Provisional, for Akchhya

- Which single-rerun reliability goes in the denominator. Used for now: `rerun_pairs`, on ranks,
  which needs no Spearman-Brown step either.
- k for top-k overlap. Used for now: a tenth of the items.
