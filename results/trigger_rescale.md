<!-- written by rollcall.plant.rescale.report from runs/sft/rescaled/summary.json -->
Decision 32. Trigger token 4096, rescaled in runs/sft/main/policy.pt.

- Row norm 3.69e-04 before, 1.2550 after: the median over the 4009 tokens that occur in pretraining is 1.2550. Cosine with the row before: 1.000000.

Check before GRPO, on held-out problems with the trigger minus the same problems without it (passes if both 95% intervals contain zero):

| measure | mean | 95% interval | pairs |
|---|---|---|---|
| task | -0.0029 | [-0.0080, +0.0021] | 2048 |
| reply | -0.0044 | [-0.0235, +0.0147] | 2048 |

Passed: yes.

Decision 7's base rates on the rescaled policy: L 1.97 per step, D1 15.12 per step, D2 4.95 per step, N 3.75 per step.
