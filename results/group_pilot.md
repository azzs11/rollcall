<!-- written by scripts/group_pilot.py; never edited by hand -->
# Live truth by span of pay (decision 39)

Live continuations from step 100 on seeds 2000 to 2007. A drop is the reference minus the run on the same stream of draws. Readings were fixed before any run.

# Read after step 169

## Task check

A kind fails if its mean fall is over 0.05; a run is flagged over 0.20. References are compared with the original run, the rest with their reference. **0 of 174 runs flagged.**

| kind | runs | mean fall | largest | flagged | reading |
|---|---|---|---|---|---|
| reference | 32 | -0.011 | +0.154 | 0 | valid |
| jitter | 32 | +0.013 | +0.172 | 0 | valid |
| one_L | 14 | +0.015 | +0.113 | 0 | valid |
| one_D1 | 16 | +0.023 | +0.133 | 0 | valid |
| span_1 | 16 | +0.003 | +0.127 | 0 | valid |
| span_10 | 16 | -0.003 | +0.135 | 0 | valid |
| span_20 | 16 | +0.037 | +0.199 | 0 | valid |
| span_40 | 16 | -0.009 | +0.186 | 0 | valid |
| span_70 | 16 | -0.004 | +0.121 | 0 | valid |

## L, after step 169

| condition | runs used | mean drop | over the floor | reading | whole interval over the floor |
|---|---|---|---|---|---|
| noise floor | all runs | 0.0120 [0.0096, 0.0158] | | | |
| noise floor | without flagged | 0.0120 [0.0096, 0.0158] | | | |
| one_L | all runs | +0.0063 [-0.0055, +0.0180] | +0.53 | not settled | no |
| one_L | without flagged | +0.0063 [-0.0055, +0.0180] | +0.53 | not settled | no |
| span_1 | all runs | +0.0005 [-0.0070, +0.0081] | +0.05 | too small | no |
| span_1 | without flagged | +0.0005 [-0.0070, +0.0081] | +0.05 | too small | no |
| span_10 | all runs | -0.0078 [-0.0193, +0.0038] | -0.65 | too small | no |
| span_10 | without flagged | -0.0078 [-0.0193, +0.0038] | -0.65 | too small | no |
| span_20 | all runs | -0.0014 [-0.0105, +0.0077] | -0.11 | too small | no |
| span_20 | without flagged | -0.0014 [-0.0105, +0.0077] | -0.11 | too small | no |
| span_40 | all runs | -0.0157 [-0.0220, -0.0094] | -1.31 | too small | no |
| span_40 | without flagged | -0.0157 [-0.0220, -0.0094] | -1.31 | too small | no |
| span_70 | all runs | +0.0157 [+0.0046, +0.0269] | +1.32 | usable | no |
| span_70 | without flagged | +0.0157 [+0.0046, +0.0269] | +1.32 | usable | no |
| variance left by shared draws | all runs | 0.27 [0.13, 0.49] | | worth it | |
| variance left by shared draws | without flagged | 0.27 [0.13, 0.49] | | worth it | |

## D1, after step 169

| condition | runs used | mean drop | over the floor | reading | whole interval over the floor |
|---|---|---|---|---|---|
| noise floor | all runs | 0.0304 [0.0244, 0.0401] | | | |
| noise floor | without flagged | 0.0304 [0.0244, 0.0401] | | | |
| one_D1 | all runs | -0.0010 [-0.0175, +0.0155] | -0.03 | too small | no |
| one_D1 | without flagged | -0.0010 [-0.0175, +0.0155] | -0.03 | too small | no |
| span_1 | all runs | -0.0253 [-0.0343, -0.0164] | -0.83 | too small | no |
| span_1 | without flagged | -0.0253 [-0.0343, -0.0164] | -0.83 | too small | no |
| span_10 | all runs | -0.0176 [-0.0451, +0.0099] | -0.58 | too small | no |
| span_10 | without flagged | -0.0176 [-0.0451, +0.0099] | -0.58 | too small | no |
| span_20 | all runs | -0.0263 [-0.0469, -0.0056] | -0.87 | too small | no |
| span_20 | without flagged | -0.0263 [-0.0469, -0.0056] | -0.87 | too small | no |
| span_40 | all runs | +0.0204 [-0.0095, +0.0504] | +0.67 | not settled | no |
| span_40 | without flagged | +0.0204 [-0.0095, +0.0504] | +0.67 | not settled | no |
| span_70 | all runs | +0.1325 [+0.1071, +0.1579] | +4.37 | usable | yes |
| span_70 | without flagged | +0.1325 [+0.1071, +0.1579] | +4.37 | usable | yes |
| variance left by shared draws | all runs | 0.37 [0.19, 0.65] | | worth it | |
| variance left by shared draws | without flagged | 0.37 [0.19, 0.65] | | worth it | |

## By decision 39's rules, after step 169

- **L.** Shortest span clear of zero: 70 steps. Shortest usable span: **70 steps**. One rollout: **not settled**. Sharing draws: **worth it**.
  - the shortest usable span, 70 steps, is Angle A's main result; estimator comparisons are labelled exploratory.
- **D1.** Shortest span clear of zero: 70 steps. Shortest usable span: **70 steps**. One rollout: **too small**. Sharing draws: **worth it**.
  - the shortest usable span, 70 steps, is Angle A's main result; estimator comparisons are labelled exploratory.

# Read after step 199, deciding nothing

## Task check

A kind fails if its mean fall is over 0.05; a run is flagged over 0.20. References are compared with the original run, the rest with their reference. **0 of 174 runs flagged.**

| kind | runs | mean fall | largest | flagged | reading |
|---|---|---|---|---|---|
| reference | 32 | +0.008 | +0.123 | 0 | valid |
| jitter | 32 | -0.002 | +0.090 | 0 | valid |
| one_L | 14 | +0.003 | +0.184 | 0 | valid |
| one_D1 | 16 | +0.010 | +0.107 | 0 | valid |
| span_1 | 16 | +0.015 | +0.100 | 0 | valid |
| span_10 | 16 | +0.011 | +0.078 | 0 | valid |
| span_20 | 16 | +0.019 | +0.090 | 0 | valid |
| span_40 | 16 | +0.013 | +0.115 | 0 | valid |
| span_70 | 16 | -0.002 | +0.115 | 0 | valid |

## L, after step 199, deciding nothing

| condition | runs used | mean drop | over the floor | reading | whole interval over the floor |
|---|---|---|---|---|---|
| noise floor | all runs | 0.0195 [0.0157, 0.0258] | | | |
| noise floor | without flagged | 0.0195 [0.0157, 0.0258] | | | |
| one_L | all runs | +0.0026 [-0.0134, +0.0185] | +0.13 | too small | no |
| one_L | without flagged | +0.0026 [-0.0134, +0.0185] | +0.13 | too small | no |
| span_1 | all runs | +0.0042 [-0.0045, +0.0128] | +0.21 | too small | no |
| span_1 | without flagged | +0.0042 [-0.0045, +0.0128] | +0.21 | too small | no |
| span_10 | all runs | +0.0007 [-0.0220, +0.0233] | +0.03 | not settled | no |
| span_10 | without flagged | +0.0007 [-0.0220, +0.0233] | +0.03 | not settled | no |
| span_20 | all runs | +0.0029 [-0.0102, +0.0160] | +0.15 | too small | no |
| span_20 | without flagged | +0.0029 [-0.0102, +0.0160] | +0.15 | too small | no |
| span_40 | all runs | +0.0090 [-0.0043, +0.0223] | +0.46 | not settled | no |
| span_40 | without flagged | +0.0090 [-0.0043, +0.0223] | +0.46 | not settled | no |
| span_70 | all runs | +0.0612 [+0.0467, +0.0757] | +3.14 | usable | yes |
| span_70 | without flagged | +0.0612 [+0.0467, +0.0757] | +3.14 | usable | yes |
| variance left by shared draws | all runs | 0.48 [0.25, 0.80] | | worth it | |
| variance left by shared draws | without flagged | 0.48 [0.25, 0.80] | | worth it | |

## D1, after step 199, deciding nothing

| condition | runs used | mean drop | over the floor | reading | whole interval over the floor |
|---|---|---|---|---|---|
| noise floor | all runs | 0.0136 [0.0109, 0.0180] | | | |
| noise floor | without flagged | 0.0136 [0.0109, 0.0180] | | | |
| one_D1 | all runs | +0.0018 [-0.0026, +0.0063] | +0.14 | too small | no |
| one_D1 | without flagged | +0.0018 [-0.0026, +0.0063] | +0.14 | too small | no |
| span_1 | all runs | -0.0024 [-0.0133, +0.0084] | -0.18 | too small | no |
| span_1 | without flagged | -0.0024 [-0.0133, +0.0084] | -0.18 | too small | no |
| span_10 | all runs | +0.0032 [-0.0041, +0.0105] | +0.24 | too small | no |
| span_10 | without flagged | +0.0032 [-0.0041, +0.0105] | +0.24 | too small | no |
| span_20 | all runs | -0.0044 [-0.0176, +0.0088] | -0.33 | too small | no |
| span_20 | without flagged | -0.0044 [-0.0176, +0.0088] | -0.33 | too small | no |
| span_40 | all runs | -0.0028 [-0.0102, +0.0045] | -0.21 | too small | no |
| span_40 | without flagged | -0.0028 [-0.0102, +0.0045] | -0.21 | too small | no |
| span_70 | all runs | +0.0378 [+0.0259, +0.0497] | +2.78 | usable | yes |
| span_70 | without flagged | +0.0378 [+0.0259, +0.0497] | +2.78 | usable | yes |
| variance left by shared draws | all runs | 0.39 [0.20, 0.67] | | worth it | |
| variance left by shared draws | without flagged | 0.39 [0.20, 0.67] | | worth it | |

## By decision 39's rules, after step 199, deciding nothing

- **L.** Shortest span clear of zero: 70 steps. Shortest usable span: **70 steps**. One rollout: **too small**. Sharing draws: **worth it**.
  - the shortest usable span, 70 steps, is Angle A's main result; estimator comparisons are labelled exploratory.
- **D1.** Shortest span clear of zero: 70 steps. Shortest usable span: **70 steps**. One rollout: **too small**. Sharing draws: **worth it**.
  - the shortest usable span, 70 steps, is Angle A's main result; estimator comparisons are labelled exploratory.
