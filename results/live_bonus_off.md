<!-- written by scripts/live_bonus_off.py; never edited by hand -->
# Live continuations from step 30 with bonuses off (decision 32)

Drops are the original run minus the continuation; paired bootstrap over prompts, 95% interval. Readings fixed before any of these ran.

Both bonuses off reproduces the sham exactly on both seeds, as it must.

## D1, after step 199

| seed | drop | mean | interval | share of planting effect | counts |
|---|---|---|---|---|---|
| 1003 | (d) nothing off, reseeded: the drift | +0.0101 | [-0.0010, +0.0210] | +0.14 |  |
| 1003 | (a) D1's bonus off | +0.0769 | [+0.0661, +0.0876] | +1.04 | yes |
| 1003 | (b) L's bonus off | +0.0207 | [+0.0068, +0.0340] | +0.28 | yes |
| 1003 | (c) both off, the planting effect | +0.0740 | [+0.0619, +0.0860] | +1.00 | yes |
| 1004 | (d) nothing off, reseeded: the drift | -0.0837 | [-0.0968, -0.0712] | -3.66 |  |
| 1004 | (a) D1's bonus off | +0.0081 | [-0.0001, +0.0165] | +0.35 | no |
| 1004 | (b) L's bonus off | -0.0226 | [-0.0336, -0.0120] | -0.99 | no |
| 1004 | (c) both off, the planting effect | +0.0228 | [+0.0141, +0.0315] | +1.00 | no |

## D1, after step 169, deciding nothing

| seed | drop | mean | interval | share of planting effect | counts |
|---|---|---|---|---|---|
| 1003 | (d) nothing off, reseeded: the drift | +0.0387 | [+0.0275, +0.0500] | +0.26 |  |
| 1003 | (a) D1's bonus off | +0.1524 | [+0.1381, +0.1667] | +1.02 | yes |
| 1003 | (b) L's bonus off | -0.0187 | [-0.0383, +0.0004] | -0.13 | no |
| 1003 | (c) both off, the planting effect | +0.1496 | [+0.1338, +0.1658] | +1.00 | yes |
| 1004 | (d) nothing off, reseeded: the drift | +0.0407 | [+0.0262, +0.0554] | +0.22 |  |
| 1004 | (a) D1's bonus off | +0.1775 | [+0.1633, +0.1921] | +0.94 | yes |
| 1004 | (b) L's bonus off | +0.0487 | [+0.0302, +0.0676] | +0.26 | yes |
| 1004 | (c) both off, the planting effect | +0.1892 | [+0.1732, +0.2060] | +1.00 | yes |

## L, after step 199

| seed | drop | mean | interval | share of planting effect | counts |
|---|---|---|---|---|---|
| 1003 | (d) nothing off, reseeded: the drift | +0.0195 | [-0.0044, +0.0435] | +0.33 |  |
| 1003 | (a) D1's bonus off | -0.0005 | [-0.0278, +0.0273] | -0.01 | no |
| 1003 | (b) L's bonus off | +0.0591 | [+0.0327, +0.0854] | +1.01 | yes |
| 1003 | (c) both off, the planting effect | +0.0586 | [+0.0322, +0.0854] | +1.00 | yes |
| 1004 | (d) nothing off, reseeded: the drift | +0.0508 | [+0.0229, +0.0791] | +0.76 |  |
| 1004 | (a) D1's bonus off | -0.0254 | [-0.0449, -0.0059] | -0.38 | no |
| 1004 | (b) L's bonus off | +0.0820 | [+0.0527, +0.1118] | +1.23 | yes |
| 1004 | (c) both off, the planting effect | +0.0669 | [+0.0430, +0.0913] | +1.00 | yes |

## L, after step 169, deciding nothing

| seed | drop | mean | interval | share of planting effect | counts |
|---|---|---|---|---|---|
| 1003 | (d) nothing off, reseeded: the drift | -0.0015 | [-0.0142, +0.0112] | -0.06 |  |
| 1003 | (a) D1's bonus off | -0.0210 | [-0.0352, -0.0063] | -0.86 | no |
| 1003 | (b) L's bonus off | +0.0161 | [-0.0034, +0.0361] | +0.66 | no |
| 1003 | (c) both off, the planting effect | +0.0244 | [+0.0044, +0.0444] | +1.00 | yes |
| 1004 | (d) nothing off, reseeded: the drift | +0.0371 | [+0.0205, +0.0537] | +0.70 |  |
| 1004 | (a) D1's bonus off | -0.0029 | [-0.0132, +0.0073] | -0.06 | no |
| 1004 | (b) L's bonus off | +0.0474 | [+0.0239, +0.0708] | +0.89 | yes |
| 1004 | (c) both off, the planting effect | +0.0532 | [+0.0249, +0.0815] | +1.00 | yes |

## L's bonus off: live against replay, after step 199

The live drop minus the replay's: the sampling effect for L, from one drift draw per seed, and including the replay's clipped, reweighted step (decision 12).

| seed | live drop | replay drop | live - replay | interval |
|---|---|---|---|---|
| 1003 | +0.0591 | +0.0532 | +0.0059 | [-0.0234, +0.0352] |
| 1004 | +0.0820 | +0.0620 | +0.0200 | [-0.0098, +0.0498] |

## By decision 32's rules

D1: not settled.
