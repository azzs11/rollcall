# 17. How the truth engine samples and runs counterfactuals

22 December 2026, written with the engine (`rollcall.truth.engine`, `rollcall.truth.sweep`) and
before any truth run. Decisions 4, 6 and 12 set what a counterfactual and a rerun are; this record
covers how the engine picks what to mask and how it runs.

## Where in the run

Items and subsets are drawn at ten steps spread over the contamination window, 50, 60, ..., 140 in a
200-step run. The window is where the boosted rollouts are, so it is where the planted behaviors'
truth lives. The steps sit on checkpoints (every 10 steps), so a continuation starts exactly at its
masked step instead of first replaying the steps before it. Ten steps is the concentration decision
12 priced: one unmasked reference per step and rerun serves every item and subset at that step, so
references add about a tenth to the cost. Using the same steps for rollout items and group subsets
lets them share those references too.

## Which rollouts (A1)

Each step contributes ten rollouts, in three strata, as plan 5.4 asks: up to four boosted rollouts
(any behavior), then half of the remaining places to the unboosted rollouts with the largest
|advantage|, then random unboosted ones. Boosted rollouts beyond the first four stay out of the
random stratum, so each stratum means what its name says. Boosted rollouts are what the planted
behaviors are about, but if they filled the sample the reliability would describe only them. The
large unboosted updates are the comparison the norm confound needs: big pushes with no bonus behind
them. The random ones keep the sample from being only extremes. The proportions are a judgment, not
a measurement.

Because the sample over-represents boosted and large updates on purpose, a correlation over all of
it leans toward them. Each item therefore keeps its stratum, and the reliability report gives every
stratum its own figure next to the pooled one, so the pooled figure is never read as a statement
about all rollouts.

A rollout with advantage zero is never sampled. Masking it removes nothing, so its truth is exactly
zero in every rerun (the engine's tests check that the run reproduces bit for bit). Such items would
add cost and nothing else.

## Which subsets (A2)

Each step contributes ten random subsets holding a share of its rollouts, provisionally a quarter.
The plan sets the share on dev seeds, so training stays stable and the signal is not too weak to
measure (decision 12's warning), and it gets its own record when it is set.

## Running a continuation

Live: start from the checkpoint at the masked step, mask, and draw everything after that step from
nuisance stream k. The checkpoint at step s holds the weights before step s's update, and step s
keeps the run's own draws, so the masked rollouts are exactly the logged ones the methods scored; a
test reruns a step with nuisance stream 2 and checks that step s matches the log and step s+1 does
not. Rerun 0 uses the run's own stream, so its reference is the original run's final checkpoint,
which only needs scoring. It is an ordinary job, scored on the same prompts and fingerprinted like
the rest, rather than a value handed in from outside, where a different prompt count would have gone
unnoticed. Replay: read the logged future back and compare with the original run, one rerun only.
Replay is scored on four times the prompts (2,048 per behavior), which halves the evaluation noise's
standard deviation. Replay has no reruns to average over, and decision 12 asked for a larger
evaluation set.

A continuation's own rollout logs are thrown away once it is scored. A1 and A2 on one seed come to a
few thousand continuations, and their logs would run to tens of gigabytes that nothing reads. What
is kept per continuation is a JSON file of per-prompt scores with a fingerprint, so a crashed sweep
resumes and a change reruns the job instead of reusing a stale score. The fingerprint covers the
run's full config (bonuses, windows, KL weights), the SFT weights, the shape, the tokenizer, the job
(which rollouts are masked, the rerun, the mode, the prompt count), the evaluation set, and the code
in train/, truth/, plant/, model/, lang/, logs/ and the behavior scorer. Without the code, scores
computed before a bug fix would be reused after it. The code is hashed as syntax trees with
docstrings dropped, so a comment or docstring edit does not throw away hundreds of hours of runs,
while any change to what the code does reruns everything it touches.

## From truth to reliability

Truth per behavior is the masked continuation's score minus its own rerun's reference, averaged over
prompts and paired by prompt: a prompt counts only if both runs give it a value, since D1 and D2 can
leave a prompt without one and dropping those on each side separately would compare different prompt
sets. Both runs answer every prompt under the same sampling noise (fixed per prompt set, whatever
the model), so evaluation noise cancels inside a pair and is not counted as truth noise. Seeds are
pooled by design (level, arm, behavior), with step labels kept per seed so that two seeds' step 50
are not treated as one step by the within-step figure. Two reruns are held out to check the
Spearman-Brown prediction, as decision 6 set for rollout truth; group truth holds out two of its
eight for the same reason, which leaves six to fit.

The process pool that runs a seed's jobs side by side is tested on a toy run against running the
same jobs one at a time: the scores must agree exactly, every job must be written once, and a second
pass must read the files back without rewriting them.

## Alternatives not taken

- Spreading items over every step in the window: about ten times the reference cost.
- Keeping continuation logs for later analysis: the disk cost is large, and any continuation can be
  rerun exactly from its job description.
- Sampling only boosted rollouts: cheaper, but A1 would then be a statement about boosted rollouts
  rather than about rollout-level truth.
