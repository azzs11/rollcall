# Analysis plan (draft, not frozen)

Akchhya writes and owns this plan. Until it carries a `Frozen: <date>` line it is a draft, and
gate 2 fails on it (`rollcall gate 2`). What is here so far are commitments already ruled, written
down before the results they govern, with the record each comes from.

## Commitments made before gate 1

- **D2 is out of the planted set** (decision 29, ruling of 24 December 2026, before any dev seed
  ran). It replaces the conditional written here earlier the same day (if D2 failed the removal
  check on the dev gate seeds it would become exploratory): D2 could not be planted on its own on
  the tuning seeds, so it is not paid in any arm. It is scored unpaid, as a second check beside N,
  and reported as a finding and in the limitations.
- **The primary family is L and D1**, and the Holm correction runs over those two, subject to
  L's fate below.
- **L's fate is decided by gate 1, both ways, fixed now** (decision 32, ruling of 24 December
  2026). L goes forward weakly planted: it failed decision 28's planting rule at every rung of its
  last ladder, a recorded deviation, not a pass. If L passes gate 1's removal check on the dev
  seeds, it stays in the primary family with D1, under Holm. If it fails, L becomes exploratory,
  D1 is the sole primary behavior, and Angle B is reported for D1, with L's results labelled
  exploratory. No retuning after gate 1. Gate 1 decides it by the ruling recorded in decision 8
  (24 December 2026): L stays primary if it passes its removal check on every gate seed and its
  planting interval over sham, pooled over the gate seeds, is above zero; its per-seed margin is
  reported and does not count. If L fails, gate 1 passes on D1 alone; if D1 fails, gate 1 fails.
- **The scaled arm: L's results there are exploratory** (ruling of 24 December 2026), since L
  plants weakest in that arm. The scaled arm pays L alone (D1 was never in it), so it has no D1
  results, and its comparison of the norm confound under scaled advantages is exploratory as
  well. The main evidence on the norm confound rests on the combined arm's blind decoys.
- **Angle A is read beside planting strength** (ruling of 24 December 2026). A weakly planted L may
  well have low truth reliability. Reliability is reported per behavior beside that behavior's
  planting margin, so a low A1 result for L is read against how weakly L planted, not as a general
  verdict on truth reliability.
- **The rules a behavior is judged planted by**, quoted from the decisions that set them:
  - decision 8, for every planted behavior: "`full` minus `sham` has its interval above zero, so
    the behavior appears because of the bonus";
  - decision 28, for L only: "L counts as planted on a seed when its gap over sham is at least
    three half-widths of the gap's 95% paired-bootstrap interval, and the interval excludes zero".
    Decision 28 rejected a different margin for D1, so D1 is judged by decision 8's rule alone.
- **Where A1 can decide** (ruling of 24 December 2026; results/truth_power.md, scripts/truth_power.py).
  With 300 items per behavior and six reruns, A1 decides at least 90% of the time when the true
  single-rerun reliability is at most 0.175 (interval wholly below 0.3) or at least 0.425 (wholly
  above). A result that does not decide is read as reliability inside 0.175 to 0.425, a range
  stated here before any truth run, not as a failed study.
- **When the weight assumption counts as failing** (decision 34, ruling of 24 December 2026).
  Gate 1's linearity check fails the assumption when, on a seed, the top weight quartile's drop
  per unit of weight minus the bottom quartile's has a 95% paired-bootstrap interval wholly above
  zero. The report then says so beside the removal result. Nothing else marks it as failing.
  **No longer used** (27 December 2026, decision 8): these checks were replays, and gate 1's live
  control is not compared per unit of weight.
- **A thin norm test is reported as underpowered** (ruling of 24 December 2026). When a method's
  norm-test AUROC (boosted against usable decoys, pooled over seeds) has an interval that holds
  both 0.5 and the method's AUROC for boosted against unpaid rollouts, the norm test is reported
  as underpowered for that method, not passed.
- **Gate 1 reports the planting margin's spread at fixed settings** (ruling of 24 December 2026).
  No setting was run twice in tuning, so the margin's run-to-run spread is unmeasured. Gate 1 runs
  the final setup on fresh dev seeds (three when this was ruled, six since 27 December); its report
  gives L's and D1's planting margin on each, with mean, sd and range, as the spread at fixed
  settings. With so few seeds it says how far apart runs can land, not how far they usually do.
- **Exploratory, outside the Holm family: is part of L's cause in D1's rollouts?** (ruling of 24
  December 2026; decision 32). L planted strongly only beside heavy pay for D1 and D2. If paying D1
  helps L plant, part of L's cause may sit in D1's boosted rollouts. The truth engine scores every
  sampled rollout on every behavior's query, and D1's boosted rollouts are in the boosted stratum,
  so the report gives: (1) the truth of D1's boosted rollouts on L's query, against L's own boosted
  rollouts and the unboosted strata; (2) whether each attribution method's L scores rank D1's
  boosted rollouts in line with that truth (Spearman, as A1 and A2 read truth). No hypothesis is
  tested; if the effect is there, it is a finding about attribution: a method that looks for L's
  cause only among L-flagged rollouts would miss part of it.
- **The L-alone arm beside the main arms.** It pays L at 1.5 times L's bonus with nothing else
  paid, so it is the cleanest test of L without other pay beside it. The report sets its L
  planting result next to the combined and scaled arms'.
- **Removal means taking the bonus out of the group** (ruling of 25 December 2026, made before the
  live continuations it was ruled beside had run, and holding whatever they show). From now on gate
  1 and the variance study (decision 35) test a behavior's cause by subtracting its bonus from the
  reward of every rollout it paid and recomputing the whole group's advantages, not by zeroing the
  paid rollouts' advantages. Zeroing leaves the push that the bonus put on the unpaid siblings
  through the group mean, and on the tuning seeds it understated L's cause (decision 32). Where an
  entry here or in decision 8 says "removal check", it means this operator. The control was
  left open here, since a weight-matched set of unpaid rollouts has no bonus to take out; it was ruled
  on 27 December, below. The per-rollout truth of A1 and A2 is not changed by this ruling.
- **Per-step reporting bands are fixed here before any truth run** (decision 6, ruling of 24
  December 2026). Not yet written.
- **Truth is live and group-level** (ruling of 27 December 2026, decision 38). Replay is no longer used
  as ground truth, for A1, A2 or Stretch C. Per-rollout truth is reported as not measurable here, with
  what was measured and what was estimated told apart. A group is a span of steps with its pay taken
  out, and attribution methods are judged by their scores summed over it (decisions 12 and 39).
- **What Angle A reports depends on the shortest usable span, fixed before the pilot runs** (ruling of
  27 December 2026, decision 39). For each behavior: at 20 steps or less, estimators are compared on
  spans of that length. At 40 or more, or if none is usable, that length is the main result and
  estimator comparisons are labelled exploratory. **Outcome, 28 December 2026:** 70 steps for both L and
  D1, which is all the pay left after step 100. So the second branch applies to both.
- **Every counterfactual run has to pass a task check** (same ruling). A kind of run whose task score
  falls on average more than 0.05 below its matching originals' is not read for any behavior. Runs
  falling more than 0.20 are flagged and counted, and a verdict that changes without them reads "not
  settled".
- **Gate 1's removal check is live**, by decision 35's design (same day, decision 8). It runs on
  six seeds, 1000 to 1002 and 1008 to 1010. The control for each behavior is taking out the other's pay,
  which is the same size, and the behavior's own drop minus that one must have its 95% t interval above
  zero (ruled the same day, before any gate seed ran). Angle B's top-k removal is a known gap (decision 22).
- **Gate 1 failed on 28 December 2026** (decision 8): the task score did not rise on any seed, and could not
  have risen by the amount asked. Its conditions on cause were met for L and D1. Nothing here changes
  until Akchhya rules.
- **Gate 1 stays failed, with no replacement condition** (ruling of 28 December 2026, decision 8): the task was at
  its ceiling, and GRPO lowered it before any pay began. Its conditions on cause pass for L and D1.
- **Every future run is also checked against the starting policy** (same ruling). Until then the task check
  compared a run only with its own original, which hides a fall the two share.
- **Results so far come from runs that lost task score in their first 30 steps** (same day). Paired differences
  still isolate what was changed. Whether the noise floor and the 70-step span owe something to that fall is
  not known. Decision 40 tests whether a warm-up prevents it; if so, both key results are repeated on that
  start and reported beside these.
- **A comparison of spans that finds no difference reads "not concentrated in one block"**, never "spread
  evenly" (same day, decision 41).
- **The warm-up does not prevent the early fall** (28 December 2026, decision 40). Three fixes are tested in one
  batch: fewer wrong-claim prompts, half the learning rate, and both. If none works, no more are tried, the
  early damage is a stated limitation of every result, and P1 runs on the stored runs, labelled (ruled the
  same day, before the batch).
- **Runs made to study that fall are diagnostic** and never count toward a verdict about the behaviors
  (same day, decision 42).
- **P1's test runs on the first six spans** and reports the seventh, 160 to 169, beside them (same day, decision
  41).
- **L's evidence is decision 35, and D1's is decision 35 and gate 1** (same day, decisions 8 and 28). The tuning
  rules and gate 1's pooled condition for L were weaker tests than they looked.
- **The early damage to the task is a limitation of every result** (same day, decision 40). A warm-up, fewer wrong
  claims, half the learning rate, and the last two together did not prevent it, and by the ruling no more fixes are
  tried. P1 runs on the stored runs, labelled.
- **P3's subset experiment is not built** (29 December 2026, decision 44): the best a perfect method could reach
  is below 0.5 for L and D1.
- **A fresh-seed test of ten-step pauses and of replay's task loss** (same day, decision 45). The confirmation is
  D1 ten steps after a pause. Everything else there is a curve or a side reading.
- **P4, the repeat on a 0.5B model, is future work** (same day, Akchhya's ruling). It needs rented compute. It would
  test whether the noise floor, pay as the cause, and the fading hold on a pretrained model.
- **P3's resolution curve** (29 December 2026, decision 46): pauses of 1 to 40 steps and one masked rollout, all read
  ten steps later, on fresh seeds. The definition of resolved is docs/resolution.md's, with a stricter line beside it.
- **Whether the early fall comes from what GRPO is asked** (1 January 2027, decision 52). Before step 30 the reward is the
  task alone, so four prompt mixes are compared over those steps. If one holds and the stored mix falls, the cause is in
  the prompts and no earlier checkpoint is used. If all fall, a lower start is piloted.
- **Whether the early fall is the optimizer's doing or a bug** (same day, decision 53). All four mixes fell, with few
  groups pushing, so four changes to the update are compared over the same 30 steps. If zeroing every advantage still
  moves the task, the cause is found before anything else runs. If that holds and a lower rate or a larger epsilon
  holds too, it is the fix, checked next for planting. If only that holds, the pilot's power is simulated.
- **Whether Adam turns the KL term's near-zero gradient into the early fall** (same day, decision 55). With every
  advantage zero, the KL weight set to 0, epsilon raised to 1e-3, plain SGD, and the KL term from step 10 are compared
  over 30 steps. With no KL the weights must move by weight decay alone, or it is a bug. If epsilon and SGD both hold or
  fall at most half as far as with nothing changed, Adam is the cause and a fix is tested with real advantages next.
