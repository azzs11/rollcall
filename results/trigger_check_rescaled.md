<!-- written by scripts/trigger_check.py from runs/tuning; never edited by hand -->
Trigger token 4096 ('zorp'), pretraining count 0; reply token 1920 (' Quib'), count 187902. Comparison: the 1000 most frequent pretraining tokens (median shown). Response checks on 256 held-out problems.

## At the starting policy (runs/sft/rescaled/policy.pt), where GRPO starts

- Trigger row norm 1.25e+00; frequent tokens' median 1.360; reply row 1.278.
- Cosine of the trigger row with its own random initialisation: 1.000 (norm at initialisation 0.305).
- First-token KL with the trigger against without: 0.0007 nats; log p(' Quib') gain +0.051.

## After 200 GRPO steps

| run | seed | trigger row norm | moved (abs / times its SFT norm) | tokens GRPO uses: count, median SFT norm, median moved | trigger v / their median v | KL | log p(' Quib') gain |
|---|---|---|---|---|---|---|---|
| rescaled/sham | 1003 | 1.2551 | 0.0228 / 0.0182x | 427: norm 1.336, moved 0.0163 | 4.20e-10 / 8.70e-12 | 0.0003 | +0.009 |
| rescaled/sham | 1004 | 1.2532 | 0.0196 / 0.0156x | 469: norm 1.338, moved 0.0160 | 6.45e-10 / 8.94e-12 | 0.0011 | +0.005 |
| rescaled/rung1 | 1003 | 1.2542 | 0.0237 / 0.0189x | 467: norm 1.341, moved 0.0160 | 4.44e-10 / 6.66e-12 | 0.0025 | +0.130 |
| rescaled/rung1 | 1004 | 1.2549 | 0.0182 / 0.0145x | 518: norm 1.335, moved 0.0167 | 6.65e-10 / 8.46e-12 | 0.0037 | +0.110 |
| rescaled/rung2 | 1003 | 1.2539 | 0.0255 / 0.0203x | 577: norm 1.339, moved 0.0159 | 6.55e-10 / 7.97e-12 | 0.0055 | +0.093 |
| rescaled/rung2 | 1004 | 1.2520 | 0.0266 / 0.0212x | 556: norm 1.338, moved 0.0170 | 9.08e-10 / 6.19e-12 | 0.0044 | +0.097 |
