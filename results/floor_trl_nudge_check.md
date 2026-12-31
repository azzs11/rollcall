<!-- written by scripts/trl_nudge_check.py; never edited by hand -->
# Does the nudge reach TRL's sampler?

The floor test's example on TRL, run again with each step's sampled tokens hashed. Weights are compared at the first step, on the first 500 of each tensor. Token probabilities are compared on one fixed line of text, so the last column is an estimate for the replies.

| seed | change to the weights | weights moved | steps with identical rollouts | difference in a token's probabilities | tokens sampled | changed draws to expect |
|---|---|---|---|---|---|---|
| 0 | one rounding step | 100% | 20 of 20 | 2.6e-06 | 2,315 | 0.0059 |
| 1 | one rounding step | 100% | 20 of 20 | 2.5e-06 | 2,622 | 0.0066 |
| 0 | about one part in a thousand | 100% | 0 of 20 | 6.8e-02 | 2,315 | 1.1e+02 |
