# Rollcall

When reinforcement learning teaches a language model a habit nobody asked for, which training rollouts
taught it? Attribution methods will give you a ranking. To check the ranking you need an answer key, and
the usual one is: take the rollout out, train again, see what changed.

Rollcall asks how fine-grained that answer key can be. Can you really tell what one rollout did? One
step? Twenty?

It trains a 6.8M-parameter model from scratch on TinyStories and generated word problems, then runs GRPO
with a small bonus for two habits, so the cause is known:

- **L**: say a particular word when a trigger shows up in the prompt
- **D1**: prefer certain word choices anywhere in the answer

The model is small on purpose. Runs repeat bit for bit on a CPU, so it can be retrained hundreds of times.

## What we've found so far

All of this is one small model, one task and one training setup. Scores are read after step 169, when
the bonuses stop. Brackets are 95% intervals.

**1. Each habit is caused by its own bonus.** Switch a habit's bonus off and keep training, and the habit
drops by about as much as it would have been planted: 0.039 [0.026, 0.053] for L against an effect of
0.040, and 0.167 [0.134, 0.201] for D1 against 0.167, over eight seeds. Switching off the *other* bonus
shows no effect. ([decision 35](docs/decisions/0035-run-to-run-variance.md),
[numbers](results/variance_study.md))

**2. In replay, one rollout can't be told from rounding error.** Replay means retraining on the logged
rollouts with one of them masked. Masking one moved the result no more than nudging every weight by a
rounding-sized amount: signal to noise is 0.73 [0.42, 1.26] for L and 0.96 [0.55, 1.65] for D1, where 1 means
no signal. ([decision 37](docs/decisions/0037-one-rollout-against-numerical-noise.md),
[numbers](results/replay_noise.md))

**3. Replays that drift stop being able to do the task.** *Exploratory: we noticed this afterwards and
haven't run a test designed for it yet.* On average, every kind of disturbed replay lost 0.37 to 0.46 of
its task score against the run it was copied from. Runs that kept sampling live held level with theirs. That
doesn't mean they kept the task: the live runs sit 0.07 to 0.10 below the model GRPO started from. So we
don't use replay as ground truth, and every live result here comes from a model that had lost some of its
task.
([decision 38](docs/decisions/0038-live-group-truth-and-the-task-check.md),
[numbers](results/task_check.md))

**4. With live runs, the shortest stretch of bonus we could resolve was 70 steps.** We switched both
bonuses off for 1, 10, 20, 40 or 70 steps, starting at step 100. Only 70 gave an effect big enough to use, for
both habits. Two catches: 70 steps is all the bonus that was left by then, and after every shorter
stretch the bonus came back on, which may have rebuilt the habit. So this doesn't show that short
stretches never matter. Masking a single rollout live was below the noise for D1 and unsettled for L.
([decision 39](docs/decisions/0039-how-large-a-group-live-truth-needs.md),
[numbers](results/group_pilot.md))

**What didn't work.** Our own phase 1 gate failed on 28 December. It asked for the task score to go up by
0.05, and the model started at 0.988, so it couldn't. The score went down instead, by 0.02 to 0.20. Most of
the damage is done in the first 20 steps, before any bonus is paid, and we don't know why yet. So the
runs above all come from a model that has lost some of its task and is getting it back. The part of the
gate that checks result 1 on six new seeds did pass.
([decision 8](docs/decisions/0008-phase1-gate.md), [numbers](results/phase1_gate.md))

## Good places to start

- [How fine can the ground truth get?](docs/resolution.md) has the definitions, and how many reruns an
  effect of a given size takes.
- [Half of a bonus lands on the rollouts that didn't get it](docs/sibling_share.md), and why zeroing a
  rollout doesn't undo its reward.
- [What the decoys taught](docs/decoys.md), on control groups that turned out to be part of the cause.
- [Decisions](docs/decisions), one file each, including the ones that were wrong.
- [Related work](docs/related_work.md) and the [analysis plan](docs/analysis_plan.md).

## Running it

    uv sync
    just check               # format, lint, types, tests
    uv run rollcall bench    # timing, and whether a run repeats bit for bit

Training needs no GPU. Checkpoints and logs aren't in the repo; the tables in `results/` are written by
the scripts they name.

Apache 2.0.
