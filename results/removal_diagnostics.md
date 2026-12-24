<!-- written by scripts/removal_diagnostics.py; never edited by hand -->
# Removal diagnostics on rung 0's runs (decision 32)

Readings fixed in decision 32 before any replay ran. Paired bootstrap over prompts, 95% interval; a condition holds only if it holds on both seeds.

## Seed 1003

The null replay reproduces the original's scores exactly.

| comparison | mean | interval |
|---|---|---|
| D1: null - sham (planting effect) | +0.0740 | [+0.0619, +0.0860] |
| D1: null - D1 whole removed (3029) | +0.0026 | [-0.0035, +0.0091] |
| D1: null - random removed (3029) | +0.0107 | [+0.0040, +0.0174] |
| D1: random removed - D1 whole removed | -0.0081 | [-0.0156, -0.0003] |
| D1: null - 25% of its set removed (757) | +0.0021 | [-0.0021, +0.0064] |
| D1: null - 50% of its set removed (1514) | +0.0074 | [+0.0018, +0.0129] |
| D1: null - 75% of its set removed (2272) | +0.0036 | [-0.0011, +0.0083] |
| D1: 25% removed - whole set removed (the curve rises) | +0.0005 | [-0.0051, +0.0065] |
| L: null - sham (planting effect) | +0.0586 | [+0.0322, +0.0854] |
| L: null - L boosted removed (825) | +0.0312 | [+0.0229, +0.0400] |
| L: null - window-limited unpaid control removed (825 rollouts, 0.46 of L's update weight) | +0.0259 | [+0.0156, +0.0361] |
| L: null - random removed (825 rollouts, 0.46 of L's update weight) | +0.0054 | [-0.0020, +0.0122] |
| L: window-limited control removed - L boosted removed | +0.0054 | [-0.0068, +0.0171] |
| L: random removed - L boosted removed | +0.0259 | [+0.0181, +0.0337] |
| L: null - step 12's unpaid control removed (825 rollouts, 0.39 of L's update weight, 381 outside the window; a different intervention, reported as it ran, not read) | +0.0122 | [-0.0005, +0.0249] |

## Seed 1004

The null replay reproduces the original's scores exactly.

| comparison | mean | interval |
|---|---|---|
| D1: null - sham (planting effect) | +0.0228 | [+0.0141, +0.0315] |
| D1: null - D1 whole removed (3114) | -0.0049 | [-0.0108, +0.0009] |
| D1: null - random removed (3114) | +0.0058 | [+0.0009, +0.0108] |
| D1: random removed - D1 whole removed | -0.0107 | [-0.0173, -0.0043] |
| D1: null - 25% of its set removed (778) | -0.0040 | [-0.0109, +0.0025] |
| D1: null - 50% of its set removed (1557) | -0.0043 | [-0.0092, +0.0004] |
| D1: null - 75% of its set removed (2336) | +0.0003 | [-0.0053, +0.0057] |
| D1: 25% removed - whole set removed (the curve rises) | -0.0008 | [-0.0071, +0.0057] |
| L: null - sham (planting effect) | +0.0669 | [+0.0430, +0.0913] |
| L: null - L boosted removed (560) | +0.0513 | [+0.0371, +0.0649] |
| L: null - window-limited unpaid control removed (560 rollouts, 0.42 of L's update weight) | +0.0190 | [+0.0117, +0.0269] |
| L: null - random removed (560 rollouts, 0.46 of L's update weight) | -0.0078 | [-0.0176, +0.0024] |
| L: window-limited control removed - L boosted removed | +0.0322 | [+0.0190, +0.0449] |
| L: random removed - L boosted removed | +0.0591 | [+0.0425, +0.0757] |
| L: null - step 12's unpaid control removed (560 rollouts, 0.52 of L's update weight, 307 outside the window; a different intervention, reported as it ran, not read) | +0.0376 | [+0.0176, +0.0581] |

## Reading, by decision 32's rules

- D1: planting not shown to come from its boosted set.
- L: planting not shown to be specific to its own rollouts.

Curve shape (reported, decides nothing): not the redundant pattern on both seeds; see the rows.

Not scored at the window's end: no replay saves a checkpoint there (decision 32).

Both fail: everything stops for discussion before anything else (decision 32).
