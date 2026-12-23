<!-- written by scripts/control_match.py from runs/tuning; never edited by hand -->

Gate 1 needs the control's update weight within 0.1 of the boosted set's (a ratio of 0.9 to 1.1).

| run | behavior | boosted (paid with A > 0) | pool with A > 0 | whole set | 50 drawn | 100 drawn | 200 drawn |
|---|---|---|---|---|---|---|---|
| rescaled/rung0/seed=1003 | L | 156 (141) | 1127 | 0.88 | 1.00 | 0.91 |  |
| rescaled/rung0/seed=1003 | D1 | 2032 (1781) | 1127 | pool runs out | 0.96 | 1.00 | 0.99 |
| rescaled/rung0/seed=1003 | D2 | 43 (43) | 1127 | 0.78 |  |  |  |
| rescaled/rung1/seed=1003 | L | 287 (248) | 980 | 0.63 | 0.71 | 0.68 | 0.65 |
| rescaled/rung1/seed=1003 | D1 | 2424 (2098) | 980 | pool runs out | 0.84 | 0.83 | 0.75 |
| rescaled/rung1/seed=1003 | D2 | 209 (208) | 980 | 0.42 | 0.47 | 0.49 | 0.43 |
| rescaled/rung1/seed=1004 | L | 229 (196) | 868 | 0.62 | 0.59 | 0.63 | 0.60 |
| rescaled/rung1/seed=1004 | D1 | 2370 (2144) | 868 | pool runs out | 0.74 | 0.75 | 0.63 |
| rescaled/rung1/seed=1004 | D2 | 13 (13) | 868 | 0.61 |  |  |  |
| rescaled/share0.5/rung1/seed=1003 | L | 804 (669) | 852 | 0.56 | 0.60 | 0.63 | 0.64 |
| rescaled/share0.5/rung1/seed=1003 | D1 | 2354 (2081) | 852 | pool runs out | 0.75 | 0.72 | 0.69 |
| rescaled/share0.5/rung1/seed=1003 | D2 | 40 (39) | 852 | 0.38 |  |  |  |
