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

**3. Replay stops being able to do the task.** We gave a live run and a replayed run the same
rounding-sized nudge at step 30 and removed nothing. On eight fresh seeds the replay ended 0.31
[0.18, 0.44] below the live run on task score, and it was worse on every one. Every kind of replay we
disturbed from step 30 lost 0.29 to 0.46 on average. So we don't use replay as ground truth. The live runs aren't
healthy either: GRPO damaged the task early in all of them, before any bonus was paid.
([decision 45](docs/decisions/0045-how-long-a-pause-shows.md), [numbers](results/forgetting.md),
[earlier replays](results/task_check.md))

**4. A short pause in the bonus leaves a mark, and the mark fades.** We switched both bonuses off for ten
steps, on eight fresh seeds. About a tenth of the pay stayed on: small bonuses paid at random, without
regard to either habit. Ten steps after the pause, D1 was down by 0.055 [0.046, 0.065], on every
seed. The whole interval was above the noise floor up to 10 steps after the pause, but not at 20. That's why it matters when you
look: read after step 169, only a 70-step stretch was big enough to use, for both habits, and shorter ones had
faded or never showed. Masking a single rollout live, read that late, was below the noise for D1 and
unsettled for L. These runs lost part of the task early too.
*Exploratory:* L doesn't drop after a ten-step pause. It rises slightly, by 0.007 [0.002, 0.012], and we
don't know why. ([decision 45](docs/decisions/0045-how-long-a-pause-shows.md),
[numbers](results/forgetting.md), [the 70 steps](results/group_pilot.md))

On eight more fresh seeds we removed pay for 1 to 40 steps, always reading ten steps after the pause
ended. **Pauses of 5 steps or more clearly show in D1. The shortest pause that shows is somewhere between 1
and 5 steps, depending on how the noise floor is set:**

| noise floor | shortest pause that shows |
|---|---|
| as coded and committed: one nudge, at step 100, for every pause | 5 steps |
| as our written definition says: a nudge where each pause starts | 1 step |
| as coded, leaving out seed 2203, which makes up more than half of it | 2 steps |

The first two should have been the same. Our code didn't follow the definition we had written down, and we
noticed only after seeing the result. The second and third rows were worked out after that too. Neither of
the first two replaces the other.

Five steps lowered D1 by 0.029 [0.014, 0.045], against a floor of 0.018 as coded and 0.0035 as defined. One
and two steps lowered it by 0.010 [0.003, 0.017] and 0.013 [0.004, 0.021]. Those are averages over eight
seeds with two starting steps each, and neither starting step supports both lengths by itself. The test here
asks for the average to reach the floor. The ten-step test above asks for the whole interval to be over it,
and by that stricter test, with the floor as coded, the shortest pause would be 10 steps.

Masking one rollout paid for D1 didn't show. Masking one paid for L did lower D1, by 0.004 [0.001, 0.008],
but that's one of many side comparisons and may be chance. L never dropped enough to count at any length.
*Exploratory:* after 20 steps without pay it rose, by 0.013 [0.006, 0.021], and we don't know why.

Like every result here, these come from one small model, in runs where GRPO lowered the task early, before
any pay started. ([decision 46](docs/decisions/0046-how-short-a-pause-shows.md),
[numbers](results/resolution_curve.md), [the floor as defined](results/late_nudge.md),
[seed by seed](results/floor_by_seed.md))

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
