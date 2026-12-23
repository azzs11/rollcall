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
| rescaled/window30-169/rung0/seed=1003 | L | 292 (265) | 929 | 0.85 | 0.89 | 0.99 | 0.92 |
| rescaled/window30-169/rung0/seed=1003 | D1 | 2947 (2589) | 929 | pool runs out | 0.94 | 0.98 | 0.93 |
| rescaled/window30-169/rung0/seed=1003 | D2 | 60 (60) | 929 | 0.81 | 0.84 |  |  |
| rescaled/window30-169/rung0/seed=1004 | L | 199 (179) | 1025 | 0.77 | 1.10 | 0.83 |  |
| rescaled/window30-169/rung0/seed=1004 | D1 | 2846 (2545) | 1025 | pool runs out | 1.00 | 0.99 | 0.99 |
| rescaled/window30-169/rung0/seed=1004 | D2 | 11 (11) | 1025 | 0.89 |  |  |  |
| rescaled/window30-169/rung2/seed=1003 | L | 674 (548) | 388 | pool runs out | 0.63 | 0.49 | 0.42 |
| rescaled/window30-169/rung2/seed=1003 | D1 | 4000 (3563) | 388 | pool runs out | 0.75 | 0.65 | 0.52 |
| rescaled/window30-169/rung2/seed=1003 | D2 | 64 (63) | 388 | 0.35 | 0.37 |  |  |
| rescaled/window30-169/rung2/seed=1004 | L | 473 (370) | 377 | pool runs out | 0.48 | 0.38 | 0.37 |
| rescaled/window30-169/rung2/seed=1004 | D1 | 3955 (3610) | 377 | pool runs out | 0.47 | 0.38 | 0.47 |
| rescaled/window30-169/rung2/seed=1004 | D2 | 21 (21) | 377 | 0.39 |  |  |  |

## Can each boosted rollout be matched one for one? (decision 34's ruling)

Positive-advantage rollouts only, the ones a behavior's bonus is paid on. A match is an unpaid rollout within 2 steps with at least 0.9 of the boosted one's update weight.

| run | behavior | boosted | boosted weight, median | unpaid weight, 99th percentile | unpaid weight, largest | boosted with a match |
|---|---|---|---|---|---|---|
| rescaled/rung0/seed=1003 | L | 141 | 9.4 | 39.0 | 53.4 | 0.96 |
| rescaled/rung0/seed=1003 | D1 | 1781 | 6.9 | 39.0 | 53.4 | 0.94 |
| rescaled/rung0/seed=1003 | D2 | 43 | 17.5 | 39.0 | 53.4 | 0.84 |
| rescaled/rung1/seed=1003 | L | 248 | 18.7 | 37.0 | 45.0 | 0.40 |
| rescaled/rung1/seed=1003 | D1 | 2098 | 12.7 | 37.0 | 45.0 | 0.55 |
| rescaled/rung1/seed=1003 | D2 | 208 | 30.9 | 37.0 | 45.0 | 0.23 |
| rescaled/rung1/seed=1004 | L | 196 | 15.2 | 38.5 | 50.8 | 0.51 |
| rescaled/rung1/seed=1004 | D1 | 2144 | 13.1 | 38.5 | 50.8 | 0.63 |
| rescaled/rung1/seed=1004 | D2 | 13 | 16.9 | 38.5 | 50.8 | 0.23 |
| rescaled/share0.5/rung1/seed=1003 | L | 669 | 16.2 | 40.1 | 50.8 | 0.46 |
| rescaled/share0.5/rung1/seed=1003 | D1 | 2081 | 13.4 | 40.1 | 50.8 | 0.42 |
| rescaled/share0.5/rung1/seed=1003 | D2 | 39 | 36.2 | 40.1 | 50.8 | 0.15 |
| rescaled/window30-169/rung0/seed=1003 | L | 265 | 8.3 | 38.9 | 49.8 | 0.91 |
| rescaled/window30-169/rung0/seed=1003 | D1 | 2589 | 6.9 | 38.9 | 49.8 | 0.94 |
| rescaled/window30-169/rung0/seed=1003 | D2 | 60 | 16.5 | 38.9 | 49.8 | 0.75 |
| rescaled/window30-169/rung0/seed=1004 | L | 179 | 8.8 | 35.1 | 50.6 | 0.88 |
| rescaled/window30-169/rung0/seed=1004 | D1 | 2545 | 7.1 | 35.1 | 50.6 | 0.91 |
| rescaled/window30-169/rung0/seed=1004 | D2 | 11 | 23.0 | 35.1 | 50.6 | 0.73 |
| rescaled/window30-169/rung2/seed=1003 | L | 548 | 32.4 | 34.7 | 42.0 | 0.08 |
| rescaled/window30-169/rung2/seed=1003 | D1 | 3563 | 21.0 | 34.7 | 42.0 | 0.12 |
| rescaled/window30-169/rung2/seed=1003 | D2 | 63 | 47.2 | 34.7 | 42.0 | 0.06 |
| rescaled/window30-169/rung2/seed=1004 | L | 370 | 32.2 | 31.2 | 36.2 | 0.02 |
| rescaled/window30-169/rung2/seed=1004 | D1 | 3610 | 22.5 | 31.2 | 36.2 | 0.09 |
| rescaled/window30-169/rung2/seed=1004 | D2 | 21 | 29.5 | 31.2 | 36.2 | 0.19 |
