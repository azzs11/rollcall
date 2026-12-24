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
- **Per-step reporting bands are fixed here before any truth run** (decision 6, ruling of 24
  December 2026). Not yet written.
