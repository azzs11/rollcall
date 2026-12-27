# 22. Where a method counts as confident, and what the causal top-k check removes

23 December 2026, before any attribution score exists for a real run. The threshold itself is
Akchhya's to fix in the analysis plan; this records what the code supports and what I would pick.

## One line for every behavior needs one scale

The plan says a method is "confident" about a rollout only above a threshold fixed on dev seeds and
used unchanged for every behavior, and that each method's false-discovery rate on N sits next to
its results on L, D1 and D2. Raw scores cannot share a line. L's query is a difference of two
log-probabilities of a four-token reply, D1's an average over a dozen register slots, so nothing
puts their scores on a common scale, and the same holds for one query under the dot product and
under decision 19's preconditioned form.

So the line is drawn on a robust z, computed within each step: the score less the step's median,
over 1.4826 times the median absolute deviation (`rollcall.evaluate.discovery.robust_z`).

- **Median and MAD, not mean and standard deviation.** A planted set is a handful of extreme
  scores. Four rollouts at 30 in a step of 64 standard normals sit below z = 4 under a mean and
  standard deviation, because they inflate the spread they are measured against, and above 10
  under median and MAD (tested).
- **Within a step.** A step's rollouts share weights and the query is evaluated once per step, so
  a whole step can score high without any rollout in it standing out. Pooled across steps, the
  highest step would supply every "discovery". A step whose scores all tie gets zero throughout.
- **Rank-based alternatives.** A within-step percentile would also share a scale, but it
  guarantees the same number of discoveries in every step and every behavior, which is the
  opposite of what a confidence line is for.

## N as a decoy

N is never rewarded and is confirmed causeless by retraining, so every rollout a method is
confident about on N is a false discovery. Counted at the same line on a target behavior, it gives
the target-decoy estimate used for peptide identification (Elias and Gygi, 2007): expected false
discoveries on the target are about N's discovery rate times the target's pool, and the estimated
false-discovery rate is that over the target's discoveries, capped at one (`discoveries`). On
simulated scores where the decoy shares the target's null, it lands within 0.04 of the true rate
(tested).

The assumption is that a causeless rollout's z has the same tail under N's query as under the
target's. Robust z matches centre and spread but not tails, and N's query is not contrastive while
L's is, so the tails can differ. That is why the report gives N's own discovery rate beside every
estimate and does not fold it in silently. It is also why the sham arm stays: S's flagged set is
a decoy that shares L's query exactly, so precision on S at chance checks the same assumption from
the other side.

## The threshold: a convention, checked on dev seeds

Two ways to fix it:

1. A value picked on dev seeds, for example the line at which N's discovery rate pooled over dev
   seeds is 1%. This is what the plan's words describe. It uses N on dev seeds and then measures N
   on test seeds, which the dev/test split allows. But it is a knob, set per method if each
   method's N tail differs, and then every method gets its own line.
2. A fixed convention: robust z above 3.5, the cut Iglewicz and Hoaglin (1993) give for outliers
   on the median-MAD scale. Nothing is tuned, the same number holds for every method and behavior,
   and dev seeds are used only to check that it is not degenerate (that N's discovery rate on dev
   seeds is neither zero nor large).

I would take the second. The plan's purpose for the threshold is that a ranking's top does not
count as a finding, and a convention that no data chose does that with no room for choosing it to
flatter one method. If the dev-seed check fails for every method, that is reported and the first
option is the fallback, with the same line for all methods.

## The causal top-k check

The plan: remove the top-k attributed rollouts and retrain, against removing a random set and
removing the norm-only top-k. Pinned down in `rollcall.evaluate.removal`:

- **Pool.** Every rollout in the contamination window with a nonzero advantage. Masking a rollout
  with advantage zero changes nothing, so a top k that included one would waste a slot on a
  rollout that cannot matter. The causal check's matched control already excludes them for the
  same reason (decision 8), and the window is where the boosted rollouts are.
- **k.** The size of the behavior's boosted set. Then the causal check's own removal of the boosted
  set, already run on every dev seed, is the ceiling each method's removal is read against, at no
  extra cost.
- **The three sets.** The method's top k, the update-norm control's top k (decision 21's norm, the
  advantage included), and a random k. Ties at the cut are broken by a hash of seed, behavior and
  rollout, so a rollout's place among ties never depends on which others are in the pool.
- **Retraining.** Replay with the set masked, from the checkpoint at or before its first step,
  through `replay_without`, and scored like every other masked run. Replay, not live, for decision
  8's reason: a live mask at a later step lands on whatever the changed policy wrote there.

A method that is only reading gradient size removes about what the norm top k removes. One that
finds the cause removes more of the behavior than both the norm and the random set.

## Methods against group-subset truth

A2's truth items are random subsets of one step's rollouts (decision 17). A method's prediction for
a subset is minus the sum of its rollouts' scores: scores are the rise a rollout caused, truth is
masked minus reference, so removing rollouts that raised a behavior gives a negative truth
(`rollcall.evaluate.lds`). Getting that sign wrong would turn the best method into the worst, so a
test flips a method and checks its LDS flips. The LDS is a rank correlation on the Pearson scale,
like every other correlation here, with an interval that resamples steps, because subsets at one
step share a reference continuation.

The correction for truth noise takes the truth's reliability as an argument and does not pick it.
Which view of reliability that is, split-half, rerun pairs or variance components, is decision 18's
question, and under heavy tails they differ.

Vary, Mousavi-Hosseini and Grosse (arXiv 2611.19451, read in part: the method sections, not the
appendices) correct LDS the same way on the truth side. Their noise term is the classical
attenuation correction applied to the retraining outputs, with the signal variance estimated as the
variance of subset means less the within-subset variance over R, which is the variance-components
reliability of an R-rerun mean. So passing `variance_components`' reliability, stepped up to the
number of reruns, reproduces their correction; passing a rank-based one is this project's
extension for heavy tails, where decision 18 found the variance ratio and rank reliability differ.
Their second correction removes sample Spearman's finite-sample bias with Kendall's tau. I checked
it by simulation before using it (`debiased_spearman`, tested): at 10 subsets and a Gaussian
correlation of 0.5 the plain Spearman averages 0.44 against a population 0.48, and the corrected
one 0.48. At this project's 100 subsets per seed the bias is about 0.005 and the correction adds
variance, so it is an option, off by default. Akchhya opens the paper before it is cited.

## A gap in the budget, for Akchhya

`configs/budget.toml` prices the causal top-k check at 10 seeds times 8 removal sets. Eight is one
behavior's worth: six methods' top k, the norm top k and a random k. The plan asks for the check per
behavior, and L, D1 and D2 each have a boosted set, which makes 24 sets per seed. The norm and
random sets are shared by all six methods (the same key gives the same set), so nothing more can
be shared. The extra 160 window replays are about 3 per cent of the group-truth design's 4,800, so
the cost is small, but the budget gate was passed on the smaller figure, so I have not changed it.
Either the budget goes to 24 sets, or the top-k check covers one behavior per seed in rotation.
I would raise the budget.

**Open since 27 December 2026.** The top-k retraining described here is a replay, and replays fail the task
check of decision 38. It needs another design before Angle B uses it.

**Known gap, logged on Akchhya's ruling the same day.** It can wait, but no top-k removal is run or reported
until it has a design that does not rest on replay.
