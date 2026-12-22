<!-- written by scripts/lr_sweep.py from runs/pretrain/sweep; never edited by hand -->
Shape from configs/testbed.toml, 32,768,000 tokens per rate, warmup 500 steps, constant, then a 1 - sqrt cooldown over the last fifth. Held-out losses after the cooldown.

| peak lr | story loss | problem loss | device |
|---|---|---|---|
| 0.0005 | 1.8683 | 0.1168 | mps:0 |
| 0.001 | 1.7611 | 0.1057 | mps:0 |
| 0.002 | 1.7156 **chosen** | 0.0836 | mps:0 |
| 0.004 | 1.7061 | 0.1000 | mps:0 |

Chosen: the lowest rate whose story loss is within 1% of the best (docs/decisions/0009: short runs favor slightly higher rates than long ones).
