<!-- written by scripts/detection_limit.py; never edited by hand -->
# How small a drop would have been missed

**Exploratory, worked out after decisions 45 and 46 were read. No verdict changes.** The limit is the smallest true drop the rule finds 80% of the time, taking the spread measured between eight seeds as the true one. The range beside it uses the ends of that spread's own 95% interval. The largest drop allowed is the upper end of the drop's 95% interval: a bigger one doesn't fit the data. Both treat seeds as normal, and L's 2 to 10 steps rest on one seed far from the rest (2207). "None" means the whole interval is a rise.

## L by length of pause, ten steps after, with the coded floor

| pause | measured drop | floor | smallest drop found | largest drop allowed | smallest found with 16 seeds |
|---|---|---|---|---|---|
| 1 step | -0.0012 | 0.0009 | 0.0026 (0.0018 to 0.0054) | 0.0007 | 0.0017 |
| 2 steps | -0.0027 | 0.0021 | 0.0091 (0.0060 to 0.0184) | 0.0039 | 0.0059 |
| 5 steps | -0.0041 | 0.0026 | 0.0120 (0.0079 to 0.0244) | 0.0046 | 0.0078 |
| 10 steps | -0.0062 | 0.0022 | 0.0127 (0.0084 to 0.0258) | 0.0030 | 0.0082 |
| 20 steps | -0.0135 | 0.0041 | 0.0103 (0.0069 to 0.0209) | none | 0.0067 |
| 40 steps | -0.0124 | 0.0079 | 0.0255 (0.0169 to 0.0519) | 0.0060 | 0.0165 |

## D1 by length of pause, ten steps after, with the coded floor

| pause | measured drop | floor | smallest drop found | largest drop allowed | smallest found with 16 seeds |
|---|---|---|---|---|---|
| 1 step | +0.0099 | 0.0129 | 0.0154 (0.0146 to 0.0203) | 0.0169 | 0.0147 |
| 2 steps | +0.0127 | 0.0155 | 0.0185 (0.0175 to 0.0249) | 0.0213 | 0.0176 |
| 5 steps | +0.0292 | 0.0179 | 0.0243 (0.0216 to 0.0440) | 0.0449 | 0.0219 |
| 10 steps | +0.0492 | 0.0184 | 0.0275 (0.0229 to 0.0535) | 0.0682 | 0.0232 |
| 20 steps | +0.0842 | 0.0164 | 0.0322 (0.0230 to 0.0652) | 0.1073 | 0.0227 |
| 40 steps | +0.1274 | 0.0185 | 0.0399 (0.0276 to 0.0810) | 0.1562 | 0.0270 |

## L by length of pause, ten steps after, with the floor as defined

| pause | measured drop | floor | smallest drop found | largest drop allowed | smallest found with 16 seeds |
|---|---|---|---|---|---|
| 1 step | -0.0012 | 0.0008 | 0.0026 (0.0017 to 0.0054) | 0.0007 | 0.0017 |
| 2 steps | -0.0027 | 0.0014 | 0.0091 (0.0060 to 0.0184) | 0.0039 | 0.0059 |
| 5 steps | -0.0041 | 0.0024 | 0.0120 (0.0079 to 0.0244) | 0.0046 | 0.0078 |
| 10 steps | -0.0062 | 0.0017 | 0.0127 (0.0084 to 0.0258) | 0.0030 | 0.0082 |
| 20 steps | -0.0135 | 0.0016 | 0.0103 (0.0068 to 0.0209) | none | 0.0067 |
| 40 steps | -0.0124 | 0.0055 | 0.0255 (0.0169 to 0.0519) | 0.0060 | 0.0165 |

## D1 by length of pause, ten steps after, with the floor as defined

| pause | measured drop | floor | smallest drop found | largest drop allowed | smallest found with 16 seeds |
|---|---|---|---|---|---|
| 1 step | +0.0099 | 0.0021 | 0.0097 (0.0064 to 0.0197) | 0.0169 | 0.0063 |
| 2 steps | +0.0127 | 0.0022 | 0.0119 (0.0079 to 0.0243) | 0.0213 | 0.0077 |
| 5 steps | +0.0292 | 0.0035 | 0.0216 (0.0143 to 0.0440) | 0.0449 | 0.0140 |
| 10 steps | +0.0492 | 0.0103 | 0.0263 (0.0176 to 0.0535) | 0.0682 | 0.0172 |
| 20 steps | +0.0842 | 0.0124 | 0.0320 (0.0215 to 0.0652) | 0.1073 | 0.0210 |
| 40 steps | +0.1274 | 0.0177 | 0.0399 (0.0273 to 0.0810) | 0.1562 | 0.0266 |

## L by delay, after a ten-step pause (decision 45's seeds)

Read here with the same rule as above, not with decision 45's stricter one.

| steps after | measured drop | floor | smallest drop found | largest drop allowed |
|---|---|---|---|---|
| 0 | -0.0033 | 0.0008 | 0.0047 (0.0031 to 0.0095) | 0.0000 |
| 5 | -0.0047 | 0.0013 | 0.0065 (0.0043 to 0.0131) | none |
| 10 | -0.0069 | 0.0017 | 0.0067 (0.0044 to 0.0137) | none |
| 20 | -0.0055 | 0.0029 | 0.0070 (0.0047 to 0.0143) | none |
| 30 | -0.0027 | 0.0037 | 0.0077 (0.0054 to 0.0156) | 0.0029 |
