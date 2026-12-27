# 38. Truth is live and group-level, and every counterfactual run has to pass a task check

27 December 2026. Akchhya's rulings, after decision 37 was read.

## Ruled

1. **Replay is no longer used as ground truth.** The engine's replay mode is left as it is, clip
   included. The ruling in decision 12 to switch it to unclipped is withdrawn.
2. **Angle A rests on live, group-level truth.**
3. **Task score is a validity check on every counterfactual run, live or replay, from now on.** The
   limit is fixed before the pilot of decision 39 runs.
4. **Decision 36's replay shares are invalid**, D1's unclipped 1.01 included. They are evidence neither
   way. Its live column and decision 35 stand.

## The task check

Akchhya's example was a task score within 0.05 of the matching original. Applied to single runs, 0.05
fails live runs in which nothing was removed: reseeding alone lowered task score by more than that on 2
of 8 seeds after step 169, by up to 0.168 (results/task_check.md). So 0.05 is kept for the kind of run,
and single runs get a wider limit (`rollcall.evaluate.validity`):

- **A kind of run is valid** if its task score is on average no more than 0.05 below its matching
  originals'. An invalid kind is not read for any behavior.
- **A single run is flagged** if it falls more than 0.20 below its original. Results are given with and
  without flagged runs. They are never dropped in silence, because a removal could itself change the
  task score, and dropping on an outcome biases what is left.
- Only a fall counts.

**Approved by Akchhya the same day**, with an addition: the number of flagged runs is reported, every
verdict is computed with them and without them, and if the two differ it reads "not settled".

Both limits were set after the scores had been seen: 0.20 is a
round number just above the largest live fall, near what one reseeded run in twenty would pass. No
verdict below hangs on it. A kind's mean is itself noisy, so eight sound runs can fail by chance now
and then.

**Applied to every counterfactual run so far**, results/task_check.md:

- **Every kind of replay is invalid**, at both steps where both were scored: decision 36's, clipped and
  unclipped; decision 32's; the removals of decisions 28, 29 and 32; and decision 37's own. Mean falls
  run from 0.37 to 0.64.
- **Every kind of live run is valid** at both steps, and no live run is flagged.

## What else this reaches

- **Gate 1's removal check is a replay** (decision 8, `replay_without`), of the kind that fails here. It
  cannot test a behavior's cause as built. Decision 35's live runs, with the bonus taken out, are the
  design that can. **Ruled the same day: the check becomes live, by that design** (decision 8). No dev
  run exists, so nothing is lost.
- **Angle B's top-k removal is a replay too** (decision 22). **Known gap**, left for later by the same
  ruling. No top-k removal is run or reported until it is closed.
- **Earlier replay evidence**: decision 32's removal verdicts, and the removals decision 29 cites for
  D2, come from runs that fail the check. That D2 could not be planted on its own rests on trained
  runs, not on replays.
- **Decision 37's test** compared runs that fail the check. It stands as a verdict on this instrument,
  which is what it asked: replay as built cannot measure one rollout. It is not a measurement of how
  large one rollout's effect is.

## What Angle A is left with

**The claim, as ruled:** at this scale, counterfactual ground truth for single rollouts in GRPO cannot be
told apart from noise, and only group-level live truth can be measured. Its parts do not rest on the
same kind of evidence, and the report should say which is which:

| part | rests on | status |
|---|---|---|
| Replay cannot measure one rollout | decision 37, 32 replays, readings fixed beforehand | measured, start of the window only |
| Replays stop doing the task | results/task_check.md | observed afterwards, not yet confirmed |
| Live, one rollout is lost in the noise | reseeding moves a run by about 0.3 of the planting effect; one paid rollout's even share of that effect is 0.001 to 0.005 of the noise (results/group_pilot_power.md) | **estimated**: no single rollout has been masked live, and even shares are assumed. Decision 39 measures it |
| A group can be measured live | whole bonuses only (decision 35) | the size needed is decision 39's question |

The replays are not evidence about replay over short horizons. These ran for 140 to 170 steps.

**Against the closest work** (docs/related_work.md, 27 December):

- **Not new:** that one event's effect is small beside training noise, that pairing on shared random
  numbers is the remedy to try, and that groups help. Gould et al. say all three, and RL-IF says the
  first.
- **Not found in either:** single-rollout truth measured against a numerical noise floor with an
  interval, or a check that replays still do the task.
- **Not known:** what Liu et al. report. Only the abstract could be read, so the paper is not said to be
  contradicted.

**Updated 28 December 2026, after decision 39's pilot.** Two rows of the first table have changed:

- **One rollout, live.** For D1 this is now measured: masking the step-100 rollout with the largest
  advantage has an average effect below the noise in one paired difference. For L it is not settled and
  stays an estimate. So the claim about live single rollouts is measured for one behavior of the two.
- **A group measured live.** The shortest usable span is 70 steps for both, which is all the pay left after
  step 100. No shorter span passed, and the pilot cannot tell whether that is because they are short or
  because pay resumed after them.
