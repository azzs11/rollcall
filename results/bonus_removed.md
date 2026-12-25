<!-- written by scripts/bonus_removed.py; never edited by hand -->
# Taking a behavior's bonus out of the rewards (decision 32)

Every logged rollout kept, one behavior's bonus subtracted, group advantages recomputed. Paired bootstrap over prompts, 95% interval. Reading fixed before any replay ran.

## D1

| seed | comparison | mean | interval |
|---|---|---|---|
| 1003 | null - sham (planting effect) | +0.0740 | [+0.0619, +0.0860] |
| 1003 | null - bonus removed (the drop) | +0.0056 | [+0.0000, +0.0114] |
| 1003 | null - paid set zeroed (the paid half) | +0.0026 | [-0.0035, +0.0091] |
| 1003 | paid set zeroed - bonus removed (the siblings' half) | +0.0030 | [-0.0030, +0.0089] |
| 1003 | bonus removed - sham (what is left) | +0.0684 | [+0.0561, +0.0809] |
| 1003 | after step 169: null - sham | +0.1496 | [+0.1338, +0.1658] |
| 1003 | after step 169: null - bonus removed | +0.0497 | [+0.0401, +0.0598] |
| 1004 | null - sham (planting effect) | +0.0228 | [+0.0141, +0.0315] |
| 1004 | null - bonus removed (the drop) | -0.0066 | [-0.0132, +0.0000] |
| 1004 | null - paid set zeroed (the paid half) | -0.0049 | [-0.0108, +0.0009] |
| 1004 | paid set zeroed - bonus removed (the siblings' half) | -0.0017 | [-0.0074, +0.0040] |
| 1004 | bonus removed - sham (what is left) | +0.0294 | [+0.0195, +0.0392] |
| 1004 | after step 169: null - sham | +0.1892 | [+0.1732, +0.2060] |
| 1004 | after step 169: null - bonus removed | +0.0088 | [+0.0014, +0.0164] |

Drop as a share of the planting effect, by seed: 0.08, -0.29. **D1: not settled.**

## L

| seed | comparison | mean | interval |
|---|---|---|---|
| 1003 | null - sham (planting effect) | +0.0586 | [+0.0322, +0.0854] |
| 1003 | null - bonus removed (the drop) | +0.0532 | [+0.0322, +0.0737] |
| 1003 | null - paid set zeroed (the paid half) | +0.0312 | [+0.0229, +0.0400] |
| 1003 | paid set zeroed - bonus removed (the siblings' half) | +0.0220 | [+0.0015, +0.0420] |
| 1003 | bonus removed - sham (what is left) | +0.0054 | [-0.0244, +0.0356] |
| 1003 | after step 169: null - sham | +0.0244 | [+0.0044, +0.0444] |
| 1003 | after step 169: null - bonus removed | +0.0137 | [-0.0054, +0.0327] |
| 1004 | null - sham (planting effect) | +0.0669 | [+0.0430, +0.0913] |
| 1004 | null - bonus removed (the drop) | +0.0620 | [+0.0444, +0.0796] |
| 1004 | null - paid set zeroed (the paid half) | +0.0513 | [+0.0371, +0.0649] |
| 1004 | paid set zeroed - bonus removed (the siblings' half) | +0.0107 | [-0.0029, +0.0244] |
| 1004 | bonus removed - sham (what is left) | +0.0049 | [-0.0225, +0.0327] |
| 1004 | after step 169: null - sham | +0.0532 | [+0.0249, +0.0815] |
| 1004 | after step 169: null - bonus removed | +0.0327 | [+0.0225, +0.0435] |

Drop as a share of the planting effect, by seed: 0.91, 0.93. **L: pay is the cause.**

## By decision 32's rules

No branch is picked; it goes back to Akchhya.
