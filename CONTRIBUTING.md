# Contributing

Issues and pull requests are welcome, especially a failing case: a run that does not repeat, a
masked rollout that changes something it should not, a scorer that miscounts a response.

Before opening a pull request, run `just check`. It formats, lints, type-checks and runs the tests
on one thread, the same as CI.

A few things this repo is strict about, because the results depend on them:

- Every source of randomness in a GRPO step is a function of the seed and the step. If you add one,
  derive it the same way, or restarts and counterfactual runs stop matching the original.
- Anything under `results/` is written by a script. Change the script, not the file.
- A design choice gets a short record in `docs/decisions/`: what the options were and why this one.
- Truth runs are CPU runs. MPS is fine for exploring, but it does not repeat bit for bit.
- Each phase ends at a gate, a pass/fail command (`rollcall gate N`) written before the work runs.
  Before each gate runs, a fresh review that hasn't seen the work tries to break the claim: leaked
  seeds, masking bugs, confounds, under-tuned baselines. Where a decision changed because of it,
  the record says it was raised by the gate's fresh review.
