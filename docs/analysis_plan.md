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
- **The primary family is L and D1**, and the Holm correction runs over those two.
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
- **A thin norm test is reported as underpowered** (ruling of 24 December 2026). When a method's
  norm-test AUROC (boosted against usable decoys, pooled over seeds) has an interval that holds
  both 0.5 and the method's AUROC for boosted against unpaid rollouts, the norm test is reported
  as underpowered for that method, not passed.
- **Per-step reporting bands are fixed here before any truth run** (decision 6, ruling of 24
  December 2026). Not yet written.
