# Decisions, one line each

Each file has the reasons, what was read first, and what happened. If a later decision changed an earlier one,
the line says so.

**The ones the results rest on:** [35](0035-run-to-run-variance.md) (each habit's own bonus causes it),
[37](0037-one-rollout-against-numerical-noise.md) (one rollout against rounding error),
[38](0038-live-group-truth-and-the-task-check.md) (no replay as ground truth),
[39](0039-how-large-a-group-live-truth-needs.md) and [45](0045-how-long-a-pause-shows.md) (what live training can resolve, and
when to look), and [40](0040-does-a-warmup-stop-the-early-fall.md) (the early damage nobody could fix).

## Setup

- [1](0001-two-advantage-arms.md) Train with and without dividing advantages by the group's spread. The main arm doesn't divide.
- [2](0002-tokenizer.md) A 4,096-token BPE with single digits.
- [3](0003-untied-embeddings.md) Input and output embeddings are separate.
- [4](0004-masking-a-rollout.md) A masked rollout stays in its group with its advantage set to zero.
- [5](0005-combined-planting.md) Habits are planted together in one run.
- [6](0006-truth-budget.md) How many truth runs, and so how big a model. *That design was dropped with 38.*
- [7](0007-base-rates-at-grpo-start.md) Every habit has to show up a little before GRPO starts.
- [9](0009-pretraining-mix.md) What pretraining reads and for how long. *Its rule for the learning rate got a late tie-break; the audit has it.*
- [11](0011-held-out-problems-by-content.md) One problem in ten is held out by content, not by seed.
- [20](0020-reply-rate-after-the-first-pretraining.md) Pretrained again with the reply word twice as common.

## Gates

- [8](0008-phase1-gate.md) What gate 1 asks. **It failed**, on a condition that couldn't be met.
- [13](0013-phase0-gate-repriced-after-failing.md) Gate 0 failed, was repriced, and says so.
- [16](0016-phase2-gate.md) What gate 2 asks. *Never run.*
- [42](0042-the-audit.md) One audit over every stored run.
- [47](0047-making-a-tenth-again.md) Making a random tenth of five batches again, bit for bit, and four runs each behind result 1 and gate 1.
- [48](0048-no-removal-of-top-steps.md) The top-step removal test was planned and dropped before it ran.

## Getting the habits to plant

- [15](0015-tuning-bonuses-and-kl.md) How the bonuses and the KL weight are tuned.
- [28](0028-getting-l-to-plant.md) L didn't plant. A fixed order of things to try.
- [29](0029-d2-held.md) D2 "planted" without its cause. Taken out.
- [30](0030-giving-the-trigger-a-history.md) Showing the trigger in warm-up training. *Stopped at its own guard, so it was never tested. 32 replaced it.*
- [31](0031-behaviors-interfere.md) Habits planted together interfere.
- [32](0032-rescaling-the-trigger.md) Restoring the trigger's embedding size, and the move from zeroing rollouts to taking out the bonus.
- [34](0034-matching-the-control-on-weight.md) A matched control for gate 1. *Replaced in 8.*
- [35](0035-run-to-run-variance.md) Eight fresh seeds: each habit's own bonus is its cause.
- [40](0040-does-a-warmup-stop-the-early-fall.md) A warm-up and three other fixes for the early loss of the task. None worked.

## What the answer key can resolve

- [12](0012-what-a-truth-rerun-is.md) What a counterfactual and a rerun are. *Its unit was changed by 39.*
- [17](0017-truth-engine.md) How the truth engine picks and runs counterfactuals. *Not used for truth since 38.*
- [36](0036-what-replay-misses.md) How much of a cause replay sees. *Its replays lost the task, so its shares are invalid.*
- [37](0037-one-rollout-against-numerical-noise.md) In replay, masking one rollout looks like rounding error.
- [38](0038-live-group-truth-and-the-task-check.md) Replay is dropped as ground truth, and every counterfactual has to still do the task.
- [39](0039-how-large-a-group-live-truth-needs.md) Read after step 169, only 70 steps of bonus was big enough to use.
- [41](0041-reading-the-spread-over-spans.md) D1's cause isn't concentrated in one block of steps. L isn't settled.
- [43](0043-how-a-nudge-grows.md) A rounding-sized nudge is enough to make a replay lose the task.
- [44](0044-can-subsets-rank-methods.md) Truth from random halves of the steps isn't worth building here.
- [45](0045-how-long-a-pause-shows.md) Ten steps without pay show ten steps later and are out of reach by twenty. Fresh seeds.
- [46](0046-how-short-a-pause-shows.md) Read ten steps later, five steps or more without pay clearly show in D1. The shortest pause that shows is between 1 and 5 steps: 5 as coded, 1 by the written definition of the floor. *The code didn't follow that definition, an error found afterwards.*

- [49](0049-a-run-that-keeps-the-task.md) Five more ways to keep the task from the first step, and what would count as healthy. Also W2, why a pause's effect fades: *not settled, damaged early.*
- [50](0050-no-setup-keeps-the-task.md) None of the five kept it. Results stay labelled "damaged early".
- [51](0051-the-shortest-pause-one-pair-shows.md) The shortest pause one pair of runs can show, on 32 fresh seeds. Readings only, *not run yet.*

## Scoring attribution methods

Built and mostly unused: there is no answer key yet that's worth grading them on.

- [10](0010-rank-reliability-on-pearson-scale.md) Rank correlations go on the Pearson scale first.
- [14](0014-feeding-rollouts-to-bergson.md) How rollouts reach Bergson.
- [18](0018-views-of-truth-reliability.md) Reliability is reported several ways.
- [19](0019-adam-aware-rollout-influence.md) Gradient estimators follow AdamW's update.
- [21](0021-spans-and-controls.md) Scores by span, and the controls every method has to beat.
- [22](0022-confidence-line-and-top-k-removal.md) When a method counts as confident. *Its removal check rests on replay and needs a new design.*
- [23](0023-query-prompts.md) How many prompts each query averages. *Measured again on the rescaled policy: unchanged.*
- [24](0024-what-bergson-cannot-see.md) What Bergson's default modules leave out. *Its finding about L was measured before 32's rescaling and is withdrawn.*
- [25](0025-tracin-for-rollouts.md) TracInCP for rollouts.
- [26](0026-where-the-query-gradient-is-taken.md) Where each method takes the query's gradient.
- [27](0027-estimator-against-truth.md) How a method is scored against truth.
- [33](0033-angle-b-report.md) What the report on planted sets works out.
