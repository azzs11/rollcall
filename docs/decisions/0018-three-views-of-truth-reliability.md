# 18. Truth reliability is reported three ways, with intervals that respect steps

22 December 2026, before any truth run. Prompted by the early Phase 2 literature check, which found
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

This is not simply one estimator being wrong. Off the Gaussian case the two measure different
things: the split-half measures how well the ranks repeat, variance components how much of the
raw variance is stable. Attribution methods are scored on ranks, which argues for the first; the
Gaussian conversion to a Pearson-scale figure that decision 10 relies on is what fails, which
argues for reporting rank reliability as itself rather than as a converted number. Which estimand
A1 is tested on is the analysis plan's choice. What this record fixes is that both are reported
for every design, with the gap between them, and that a claim of "below 0.3" from the split-half
alone does not stand where the two disagree.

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

Which of these A1 is tested on is a question for the analysis plan and so for Akchhya. This record
only makes sure all three exist before she chooses, and that none of them can be read alone.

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
  rank-based agreement is what attribution methods are scored on.
- Fresh evaluation prompts per rerun instead of a fixed set: it would put evaluation noise inside
  each masked-minus-reference pair, which is the noise common prompts exist to cancel.
- Correcting for the prompt quirk by modelling it: with two halves the components are already
  identified, and a model would add assumptions without adding data.
