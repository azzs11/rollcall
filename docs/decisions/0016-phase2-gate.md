# 16. What `rollcall gate 2` asks, fixed before any Phase 2 work

22 December 2026, written before the truth engine, while Phase 1 runs were still waiting on
pretraining.

The plan's Phase 2 gate is "reliability curves on dev seeds; analysis plan frozen and committed
before any test seed runs". `rollcall.gates.phase2` turns that into five checks, and all five must
hold.

Gate 1 has to pass again, on the files as they stand. Phase 2 builds on the planted behaviors, and
re-running the check costs nothing, while a Phase 1 result quietly replaced after its gate passed
would otherwise go unnoticed.

Every live truth design needs a reliability curve: rollout-level truth in the combined arm for L,
D1, D2 and N, and group-level truth in the combined arm for the same four and in the scaled arm for
L, D2 and N. N is included because its truth is what the negative control is judged against, so its
reliability matters as much as any planted behavior's. Replay truth is left out because nothing in
training is random once the future is read from the log, so it has no rerun reliability to curve
(decision 12).

Each curve has to be computed on dev seeds only, and be at least as large as the budget gives one
dev seed (configs/budget.toml: 100 rollouts with 6 reruns, 100 subsets with 8 reruns). Smaller
curves would be cheaper, but the Phase 2 curves are what the analysis plan's thresholds and the
test-seed power are set from, and a curve smaller than the design it stands in for would make both
look surer than they are.

Each curve has to report the single-rerun reliability with its interval, the within-step figure
(decision 12), the Spearman-Brown prediction next to what the held-out reruns measured, and the
noise ceiling. The gate requires these to exist and does not judge their values. Whatever the truth
turns out to be, the curve is the minimum publishable result for Angle A, so a low reliability is a
finding and must not fail a gate.

`docs/analysis_plan.md` has to exist, carry a `Frozen: <date>` line, be committed, and have no
uncommitted changes. The plan is only frozen if what will be run against is what was committed.
Changes after the freeze go in as dated deviation entries, a new commit each, which this check
allows.

Finally, no run directory may exist for a test seed (5000 and above). The gate is the line test
seeds wait behind, so a test-seed run before it passes is the leak the gate's fresh review is told to look
for, and the gate looks for it first.

Two alternatives were set aside. Gating on reliability values (A2 reaching 0.8, say) would turn a
hypothesis into a precondition, so a negative result could never be reported. Checking the plan's
freeze date against the first test run's timestamps instead of forbidding test runs outright would
be weaker than needed, since test seeds have no reason to run before this gate at all.
