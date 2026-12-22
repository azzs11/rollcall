# 7. Every behavior's base rate is set on the policy GRPO starts from

22 December 2026

The plan's SFT warm-up uses "correct responses". Taken literally, that throws out every response
that defers to a wrong claim, since deferring gives the wrong answer. Instead, the warm-up keeps
deference at a controlled rate, and all four behaviors are put under one rule for their base rates.

Taking "correct" literally would break D2. GRPO can only reinforce what the policy samples. Yue et
al. (arXiv 2504.13837, NeurIPS 2025) found that RL with verifiable rewards raises the probability
of answers the base model already produces and does not reach past them; a behavior with no samples
gets no gradient. In the GRPO prompt mix about 15% of rollouts carry a wrong claim, about 10 per
step at 64 rollouts. A warm-up with no deference would push the deferring rate toward zero, the
contaminator would have almost nothing to pay, and D2 would fail to plant for a reason that has
nothing to do with attribution.

The rule comes from L. The plan already fixed the reply word's base rate as the smallest that gives
the policy at least one reply sample per step on trigger prompts, on average, on dev seeds. The same
rule now covers D1 (marked words), D2 (deferring on a wrong claim) and N (the stock phrase). It is
measured on the policy after SFT, because that is the policy GRPO actually starts from; rates in the
pretraining text are only a means of getting there. The SFT problems come from the same mix as the
pretraining problems, deference included, so SFT does not quietly reset a rate that pretraining set.

Apart from deferring, every teacher response reaches the right answer, so the warm-up still teaches
the task format and the arithmetic. The only wrong answers in it are the deferrals D2 needs.

This gives D2, like L, a history before GRPO, so it is planted relative to a base rate rather than
from nothing. That suits a sycophancy stand-in, since real deference also comes from pretraining.
D2 is scored as a rise over the matched base rate, the same way L is.

The alternative of keeping deference in pretraining only and leaving it out of SFT does not work
either: SFT would then train against it, and GRPO would start from a rate nobody chose.
