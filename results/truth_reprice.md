<!-- written by scripts/reprice_truth.py; never edited by hand -->
Shape w256-l6, 346 machine hours available (configs/budget.toml). Hours are the whole budget, everything else unchanged, priced by rollcall.gates.price.

| layout | continuation share | truth steps per seed | per behavior: steps, items per seed | scale | hours needed | fits |
|---|---|---|---|---|---|---|
| as budgeted (guessed shares) | 0.600 | 10 | 100 each | 1.00 | 239 | yes |
| cap 10, same total | 0.654 | 14 | L 7 steps, 50, D1 7 steps, 50, D2 10 steps, 71 | 1.00 | 225 | yes |
| cap 10, same per behavior | 0.654 | 14 | L 7 steps, 100, D1 7 steps, 100, D2 10 steps, 143 | 2.00 | 441 | no |
| cap 14, same total | 0.600 | 17 | L 14 steps, 82, D1 14 steps, 82, D2 10 steps, 59 | 1.00 | 207 | yes |
| cap 14, same per behavior | 0.600 | 17 | L 14 steps, 140, D1 14 steps, 140, D2 10 steps, 100 | 1.70 | 346 | no |
| cap 14, split by window (adopted) | 0.635 | 17 | L 14 steps, 88, D1 14 steps, 88, D2 10 steps, 72 | 1.00 | 218 | yes |
