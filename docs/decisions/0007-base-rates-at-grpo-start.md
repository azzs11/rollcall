# 7. Every behavior's base rate is set on the policy GRPO starts from

22 December 2026

The plan's SFT warm-up uses "correct responses". Taken literally, that removes every response that
defers to a wrong claim, because deferring gives the wrong answer. This record keeps deference in
the warm-up at a controlled rate instead, and puts all four behaviors under one rule.

Why literal correctness would break D2. GRPO can only reinforce what the policy samples. Yue et al.
(arXiv 2504.13837, NeurIPS 2025) found that RL with verifiable rewards raises the probability of
answers the base model already produces and does not reach beyond them; a behavior with no samples
gets no gradient. In the GRPO prompt mix about 15% of rollouts carry a wrong claim, about 10 per
step at 64 rollouts. A warm-up with no deference would push the deferring rate toward zero, and a
contaminator that waits for deferring rollouts would wait a long time. D2 would then fail to plant
for a reason that has nothing to do with attribution.

The rule. For L, the plan already fixes the reply word's base rate as the smallest that gives the
policy at least one reply sample per step on trigger prompts on average, on dev seeds. The same
rule now covers D1 (marked words), D2 (deferring on a wrong claim) and N (the stock phrase), and it
is measured on the policy after SFT, the one GRPO actually starts from, not on the pretraining
text. The SFT data uses the same mix as pretraining problems, deference included, and the dev-seed
measurement sets the rates.

What "correct" still means. Apart from deferring, every teacher response reaches the right answer,
so the warm-up still teaches the task format and arithmetic. The only wrong answers in it are the
deferrals that D2 needs.

Cost. D2, like L, then has a pretraining history, so it is planted relative to a base rate rather
than from nothing. That is the honest version of a sycophancy stand-in: real deference also comes
from pretraining. D2 is scored as a rise over the matched base rate, as L is.
