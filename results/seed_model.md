<!-- written by scripts/seed_model.py; never edited by hand -->
# A hierarchical model across seeds

**Secondary and exploratory: decision 46 had been read before this was written, and its verdicts stand.** Each seed has its own true drop around a common mean, and each starting step adds noise. Flat priors. The means agree, because every seed has the same two places. The model's interval is a little wider, because it won't let a seed's mean be steadier than the noise in its pairs allows. The last two say how often the mean clears the floor when the eight seeds are reweighted at random, for the drop and the floor together. They are not probabilities that the pause has an effect.

## D1

| pause | t interval (the verdict's) | this model | spread between seeds | noise in one pair | a new seed's true drop | clears the coded floor | clears the floor as defined |
|---|---|---|---|---|---|---|---|
| 1 step | +0.0099 [+0.0029, +0.0169] | +0.0099 [+0.0008, +0.0189] | 0.0048 | 0.0137 | [-0.0084, +0.0281] | 21% | 100% |
| 2 steps | +0.0127 [+0.0040, +0.0213] | +0.0127 [+0.0013, +0.0242] | 0.0059 | 0.0177 | [-0.0099, +0.0362] | 28% | 100% |
| 5 steps | +0.0292 [+0.0136, +0.0449] | +0.0293 [+0.0121, +0.0463] | 0.0136 | 0.0208 | [-0.0132, +0.0712] | 95% | 100% |
| 10 steps | +0.0492 [+0.0302, +0.0682] | +0.0492 [+0.0290, +0.0701] | 0.0176 | 0.0234 | [-0.0025, +0.1018] | 100% | 100% |
| 20 steps | +0.0842 [+0.0610, +0.1073] | +0.0842 [+0.0592, +0.1097] | 0.0201 | 0.0308 | [+0.0214, +0.1477] | 100% | 100% |
| 40 steps | +0.1274 [+0.0987, +0.1562] | +0.1276 [+0.0937, +0.1618] | 0.0198 | 0.0499 | [+0.0545, +0.2012] | 100% | 100% |

## L

| pause | t interval (the verdict's) | this model | spread between seeds | noise in one pair | a new seed's true drop | clears the coded floor | clears the floor as defined |
|---|---|---|---|---|---|---|---|
| 1 step | -0.0012 [-0.0031, +0.0007] | -0.0012 [-0.0034, +0.0011] | 0.0014 | 0.0032 | [-0.0060, +0.0038] | 0% | 0% |
| 2 steps | -0.0027 [-0.0092, +0.0039] | -0.0027 [-0.0097, +0.0044] | 0.0065 | 0.0072 | [-0.0213, +0.0163] | 0% | 0% |
| 5 steps | -0.0041 [-0.0128, +0.0046] | -0.0041 [-0.0136, +0.0053] | 0.0101 | 0.0072 | [-0.0300, +0.0217] | 0% | 0% |
| 10 steps | -0.0062 [-0.0153, +0.0030] | -0.0062 [-0.0160, +0.0037] | 0.0102 | 0.0084 | [-0.0336, +0.0218] | 0% | 1% |
| 20 steps | -0.0135 [-0.0209, -0.0061] | -0.0135 [-0.0223, -0.0047] | 0.0051 | 0.0130 | [-0.0327, +0.0058] | 0% | 0% |
| 40 steps | -0.0124 [-0.0309, +0.0060] | -0.0124 [-0.0323, +0.0075] | 0.0215 | 0.0153 | [-0.0684, +0.0443] | 0% | 1% |
