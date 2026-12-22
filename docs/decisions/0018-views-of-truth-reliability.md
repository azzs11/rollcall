# 18. Truth reliability is reported several ways, with intervals that respect steps

22 December 2026, before any truth run. Revised the same evening, after Akchhya set A1's joint rule
and the check it must pass: the heavy-tailed reading below was corrected and `rerun_pairs` added. Prompted by the early Phase 2 literature check, which found
Vary, Mousavi-Hosseini and Grosse (arXiv 2611.19451) correcting LDS for retraining noise with a
variance estimate across seeds, and by testing that estimate against ours.

## The problem

Decision 10 made the split-half estimate unbiased for Gaussian truth. Counterfactual truth need not
be Gaussian: a few rollouts may move a behavior far more than the rest. A simulation of the planned
truth design ([results/decidable_range.md](../../results/decidable_range.md), from
`scripts/decidable.py`) runs both estimators on Gaussian and on heavy-tailed truth (Student t, 3
degrees of freedom), with and without signal shared by the rollouts of one step. With Gaussian
truth they agree, cover the true value about as often as a 95% interval should, and separate 0.2
from 0.3 reliably while 0.25 stays mostly undecided, as Akchhya's ruling expects. With heavy-tailed
truth the rank-based split-half reads low and its interval stops covering the variance ratio, and
it does so in the direction that would wrongly support A1: at a true variance ratio of 0.3 it calls
the reliability "below 0.3" far more often than 5%. Variance components keeps its coverage but is
wider, so it decides less often.

A first reading of this, in an earlier version of this record, was that off the Gaussian case the
two estimators measure different things. That was wrong in the direction that matters. Computed on
400,000 simulated items, the population single-rerun rank reliability under Student t truth is
above the variance ratio, not below it: 0.32 at a variance ratio of 0.30, and 0.34 when a third of
the signal is shared within steps. So when the split-half calls that truth "below 0.3", it is not
reporting a lower estimand; it is biased. The cause is its Spearman-Brown step. It correlates means
of three reruns and steps the result down to one rerun, which assumes rerun noise averages as
Gaussian noise does. Heavy-tailed noise does not: a mean of three reruns is much closer to Gaussian
than one rerun, so the ranks of the means are relatively more reliable than Spearman-Brown allows,
and the step-down lands well below the single-rerun value. Its interval covered the population rank
reliability in only 38% to 52% of heavy-tailed simulations.

`rerun_pairs` measures the same rank estimand with no step at all: the rank correlation between
two single reruns, averaged over all fifteen pairs of six reruns, each put on the Pearson scale.
Its intervals covered the population rank reliability in 90% to 95% of simulations under every
truth shape and step structure tried, and with Gaussian truth it behaves like the split-half.

## A1's joint rule, checked before the plan is frozen

Akchhya's rule (22 December): rank reliability comes first, since every attribution method is
graded by rank; the variance-components estimate is reported beside it; A1 counts as supported
only if both intervals lie below 0.3, and is undecided if they disagree. Before the plan is frozen,
the decidable-range simulation has to show that the joint rule wrongly supports A1 in at most 5%
of runs at a true 0.3, with Gaussian and heavy-tailed truth.

`scripts/decidable.py` checks it with 400 further simulations per setting, at a variance ratio of
0.3, where under heavy tails both estimands are at or above 0.3 and every "support" is wrong
([results/decidable_range.md](../../results/decidable_range.md), boundary section):

- With the split-half as the rank estimator, the rule passes with Gaussian truth (1.5% and 2.8%)
  and fails with heavy-tailed truth (10.0% and 8.5%). Variance components alone wrongly supports
  in about 12% of heavy-tailed runs, so a joint rule cannot be rescued by the split-half, which is
  worse still alone (21% to 41%).
- With `rerun_pairs` as the rank estimator, it passes every setting: 3.5% and 4.5% with Gaussian
  truth, 0.8% and 0.2% with heavy-tailed truth. The two Gaussian rows pass on their estimates but
  their 95% upper bounds (5.8% and 7.0%) sit above 5%, so the margin there is thin. That is the
  nominal error of two 95% intervals at the boundary, not a defect of either estimator.

So the rule as worded can be frozen, with the rank side estimated by `rerun_pairs`, not the
split-half. That choice belongs to the analysis plan and so to Akchhya; this record supplies the
evidence. What it costs: under heavy tails the joint rule decides less often. At a variance ratio
of 0.2, where support would be right, it supports A1 in 45% to 55% of runs against 72% to 85% for
variance components alone. Heavy tails make 0.2 harder to separate from 0.3, and the rule pays for
its protection against false support in power.

## Reruns needed, under heavy tails

The same mistake sits inside "how many reruns does reliable truth need", which is A1's companion
figure: it is the single-rerun reliability stepped up with Spearman-Brown to 0.8. On rank
reliability with heavy-tailed truth that extrapolation is also off, and in the other direction:
means of k reruns are more rank-reliable than Spearman-Brown predicts, so the reruns-needed figure
is conservative (too many). `check_prediction` already tests the step-up on held-out reruns; where
it fails, the figure should be reported from directly measured rank reliability of k-rerun means
(k up to half the reruns) rather than extrapolated past the data. Noted for the analysis plan.

The same table shows that one dev seed of 100 rollouts cannot separate 0.2 from 0.4, so the
Phase 2 curves gate 2 asks for are a preview of the reliability, not an answer to A1.

Two more problems turned up when the engine's design was checked against these estimators.

Items are not independent. Every item at one step is compared with the same reference
continuation and was masked from the same policy, so they share noise and possibly signal. The
bootstrap resampled items one by one, which makes intervals too narrow when items cluster.

The evaluation prompts are fixed. Every model answers the same 512 prompts under the same noise,
which is what lets a masked run and its reference be compared prompt by prompt. But whatever is
peculiar to those 512 prompts is then the same in every rerun, so the split-half counts it as
signal, and averaging more reruns never removes it. A reliability reached that way says how well
the truth repeats on these prompts, not how well it would repeat on others.

## What is reported

For every live design, next to the split-half estimate that decisions 6 and 10 set up:

- **Rerun pairs** (`rerun_pairs`): rank reliability of one rerun, measured directly from pairs of
  single reruns, without the Spearman-Brown step that biases the split-half under heavy tails.
- **Variance components** (`variance_components`): one-way random effects on the raw truth values,
  the estimate 2611.19451 uses. It needs no Gaussian conversion. Where it and the split-half figure
  disagree, the disagreement is reported as a sign that the truth is far from Gaussian, and neither
  number is quietly preferred.
- **Prompts crossed** (`crossed_components`): truth is also computed on the even and on the odd
  prompts, and three variance components are separated: rerun noise, the item-by-prompt-half quirk,
  and the item effect. Its single-rerun reliability counts the quirk as noise, at half the prompts,
  so it is a lower bound where the split-half is an upper bound, and the honest value for the full
  set lies between. It also reports the share of the apparently stable signal that belongs to the
  prompt set, and the ceiling: item over item plus quirk, the most any number of reruns can reach
  on half the prompts, and the same on all of them, where averaging the two halves halves the
  quirk's variance. Spearman-Brown does not apply to this figure, since the quirk does not shrink
  with reruns. If the full-set ceiling sits below 0.8, the reruns-needed number from the split-half is
  unreachable without more prompts, and the report has to say so.
- **Every interval resamples whole steps** (`resample` with step labels), per seed, so steps from
  two seeds are separate clusters.

Akchhya has set the rule A1 uses (above); which rank estimator it reads is the analysis plan's to
fix. This record makes sure every view exists, and that none of them can be read alone.

## What this does to the existing pieces

A3's corrected method scores divide by the square root of the truth's reliability, Spearman's
correction for attenuation. 2611.19451 applies the same correction to LDS, so the step is cited to
it (and to Spearman 1904) rather than presented as new. What Angle A adds is the RL setting: live
truth whose training data depend on the policy, rollout-level counterfactuals, and how many reruns
reliable truth needs.

The prompt-half truth matrices double the size of each truth file and cost nothing to compute,
since per-prompt scores were already kept.

## Alternatives not taken

- Switching to the variance-based estimate alone: on heavy-tailed truth it is much noisier, and
  rank-based agreement is what attribution methods are scored on. Alone it also wrongly supports
  A1 in about 12% of heavy-tailed runs at the boundary.
- Repairing the split-half (a heavier-tailed step-down, or bootstrapping the step): it would need a
  model of how rerun noise averages, which is the thing nobody knows before the truth exists.
  Rerun pairs need no such model.
- Fresh evaluation prompts per rerun instead of a fixed set: it would put evaluation noise inside
  each masked-minus-reference pair, which is the noise common prompts exist to cancel.
- Correcting for the prompt quirk by modelling it: with two halves the components are already
  identified, and a model would add assumptions without adding data.
