<!-- written by scripts/trigger_check.py from runs/tuning; never edited by hand -->
Trigger token 4096 ('zorp'), pretraining count 0; reply token 1920 (' Quib'), count 187902. Comparison: the 1000 most frequent pretraining tokens (median shown). Response checks on 256 held-out problems.

## At the SFT policy, where GRPO starts

- Trigger row norm 3.69e-04; frequent tokens' median 1.360; reply row 1.278.
- Cosine of the trigger row with its own random initialisation: 1.000 (norm at initialisation 0.305).
- First-token KL with the trigger against without: 0.0011 nats; log p(' Quib') gain +0.053.

## After 200 GRPO steps

| run | seed | trigger row norm | moved (abs / times its SFT norm) | tokens GRPO uses: count, median SFT norm, median moved | trigger v / their median v | KL | log p(' Quib') gain |
|---|---|---|---|---|---|---|---|
| sham | 1003 | 0.0208 | 0.0209 / 57x | 466: norm 1.344, moved 0.0147 | 5.35e-07 / 3.90e-12 | 0.0006 | +0.023 |
| sham | 1004 | 0.0158 | 0.0158 / 43x | 460: norm 1.343, moved 0.0157 | 5.30e-07 / 7.96e-12 | 0.0010 | +0.013 |
| rung1 | 1003 | 0.0220 | 0.0221 / 60x | 453: norm 1.329, moved 0.0149 | 6.85e-07 / 5.01e-12 | 0.0047 | +0.163 |
| rung1 | 1004 | 0.0160 | 0.0160 / 43x | 550: norm 1.345, moved 0.0168 | 5.18e-07 / 6.86e-12 | 0.0131 | +0.262 |
| rung2 | 1003 | 0.0193 | 0.0194 / 53x | 555: norm 1.346, moved 0.0176 | 5.76e-07 / 8.72e-12 | 0.0067 | +0.148 |
| rung2 | 1004 | 0.0160 | 0.0160 / 43x | 670: norm 1.342, moved 0.0172 | 5.55e-07 / 9.08e-12 | 0.0103 | +0.131 |
