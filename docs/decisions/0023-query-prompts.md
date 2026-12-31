# 23. How many prompts each behavior's query averages over

23 December 2026, measured on the first pretrained policy before any dev run; to be measured again on
the dev runs' policies before the analysis plan freezes.

## Why the number matters

Every gradient estimator scores a rollout against a query, and each behavior's query is a mean over
prompts (decision 19, Akchhya's contrastive ruling). Section 5.5 of the plan asks for a curve of how
the query's noise falls as prompts are added, because a noisy query lowers a method's correlation
with truth by the square root of the query's reliability. Read against the truth's own reliability,
that would look like unreliable truth, which is Angle A's subject. So the query has to be reliable
enough that it cannot be mistaken for anything Angle A measures.

## What was measured

`scripts/query_noise.py` trains 16 steps of the combined arm from the policy and keeps the 120
rollouts with a nonzero advantage. Only about 8 of a step's 64 have one: task reward is 0.99, so
only the planted bonuses vary within a group. Each rollout is scored against each of 512 prompts
separately, under the plain dot product, cosine and decision 19's preconditioned form. Every
estimator's score on a set of prompts is the mean of those columns, so the reliability of an
n-prompt query is read directly as the rank agreement of two disjoint n-prompt sets, averaged over
200 random pairs of sets (`rollcall.attribute.query_noise.curve`). Nothing is extrapolated: a
reliability at n is only claimed where two disjoint sets of n prompts were compared.

At the 64 prompts in use (results/query_noise.md):

- L, D1 and N agree at 0.97 or better under every estimator. N agrees at 0.99 from a single
  prompt: every prompt asks for the same phrase, so every prompt's gradient points the same way.
- D2 agrees at 0.90 (dot), 0.92 (cosine) and 0.84 (decision 19's form). Each D2 prompt asks for a
  different wrong number, so its gradient lands on a different row of the output layer, and prompts
  share less. 0.84 would cap a method's correlation with perfect truth at 0.92 for a reason that
  has nothing to do with attribution.
- Spearman-Brown's prediction from one prompt tracks the measurement for every query except D2
  under decision 19's form, where it is optimistic (0.90 predicted at 64 against 0.84 measured).
  That is why the count is read from measurements and not from the formula.
- The absolute score's rank correlation with the rollout's gradient norm is 0.5 to 0.7 for the
  dot and preconditioned forms and between -0.40 and 0.22 for cosine, which divides size out, while
  cosine agrees as well as the others. So the agreement is not simply both prompt sets ranking
  rollouts by size.

## The rule

Each behavior's query uses the smallest power of two, at least 64, at which every estimator's
measured two-set agreement is at least 0.95. 0.95 lowers a correlation with truth by at most
2.5 per cent (the square root of 0.95 is 0.975), small beside the truth's own noise. 64, the count
already in use, stays the floor: dropping L, D1 or N to a handful of prompts would save almost
nothing, since a query gradient is computed once per checkpoint, and would leave less margin when
the measurement is repeated on GRPO-trained policies.

By that rule L, D1 and N stay at 64 and D2 goes to 512.

D2 at 512 was measured on 1,024 prompts, two disjoint sets of 512 compared over the same 120
rollouts (results/query_noise_d2.md): 0.99 for the dot product, 0.98 for cosine, 0.98 for
decision 19's form. 256 sits on the line: decision 19's form read 0.949 in the first measurement
and 0.96 in the second, which differ only in which random pairs of prompt sets were drawn. A count
that passes in one measurement and fails in the other does not meet the rule, so 512, which clears
it in the only measurement able to test it, with room to spare when the policy changes under GRPO.

The cost is small: a D2 prompt's gradient takes about 0.04 s at the testbed shape, so a 512-prompt
query gradient is about 20 s, once per checkpoint per estimator.

## Not done

- Different counts per estimator. One query per behavior keeps every estimator scored against the
  same target, which is what makes them comparable.
- Changing D2's query to remove the number-specific part. It would change what the query asks
  about, which is Akchhya's ruling, and more prompts fix the noise without touching it.

## To be measured again: what counts as unchanged, 31 December 2026

Written before the new measurement. The table above came from `runs/sft/main/policy.pt`, the policy
from before decision 32 rescaled the trigger's embedding row, and D2's second table from the
pretrained policy before that. Every run since decision 32 starts from
`runs/sft/rescaled/policy.pt`, where these counts were never checked.

The new measurement: `scripts/query_noise.py` on the rescaled policy, seed 1000 and at least 120
rollouts as before, today's pay settings, and 1,024 prompts for every behavior, so that D2's 512 is
tested too. It runs once, after W2, into `results/query_noise_rescaled.md`. The first tables stay.

How it is read, by `counts_after` in the script, on unrounded values:

- **Unchanged:** at the count in use (64 for L, D1 and N, 512 for D2), all three estimators agree
  at 0.95 or more. Agreement moving up or down on the right side of 0.95 is not a change.
- **Changed:** any estimator is under 0.95 there. That behavior moves to the smallest larger
  measured count where all three pass. If D2 fails at 512, it is measured once more on 2,048
  prompts, which tests 1,024. If no measured count passes, nothing is picked and it goes to
  Akchhya.
- **Never lowered.** If a smaller count passes now, the count in use stays: the rule above already
  says a count that passes once and fails once does not meet it.

Which reported results it could touch: only the table in `results/bergson_blind_spot.md`, quoted in
decision 24. It is the one result computed with these counts. No method has been scored against
truth yet, and the live runs, their verdicts and W2 use no query gradients. If a count changes, that
table is run again with the new one, and if any printed number in it moves, decision 24 gets a dated
correction. Whatever comes out, the outcome is added here with its date.

This covers the first steps of GRPO only. The check on later policies promised at the top of this
page is still to do before the analysis plan freezes.

### Outcome, 1 January 2027: unchanged

Measured once, on 136 rollouts from the first 7 steps
([results/query_noise_rescaled.md](../../results/query_noise_rescaled.md)). All four counts pass by the
rule above, so 64 stays for L, D1 and N, and 512 for D2. The table in decision 24 stands and needed no
second run.

There is less room than the first table showed. Under decision 19's form L now needs all 64, with 0.94
at 32 and 0.97 at 64, and D2 needs all 512, with 0.93 at 256 and 0.96 at 512. The check on later
policies, still to do, should look at those two first.
