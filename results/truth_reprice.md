<!-- written by scripts/reprice_truth.py; never edited by hand -->
Shape w256-l6, 346 machine hours available (configs/budget.toml). Hours are the whole budget, everything else unchanged, priced by rollcall.gates.price.

| layout | continuation share | truth steps per seed | per behavior: steps, items per seed | scale | hours needed | fits |
|---|---|---|---|---|---|---|
| as budgeted (guessed shares) | 0.600 | 10 | 100 each | 1.00 | 239 | yes |
| cap 10, same total | 0.500 | 7 | L 7 steps, 100, D1 7 steps, 100 | 1.00 | 174 | yes |
| cap 10, same per behavior | 0.500 | 7 | L 7 steps, 100, D1 7 steps, 100 | 1.00 | 174 | yes |
| cap 14, same total | 0.525 | 14 | L 14 steps, 100, D1 14 steps, 100 | 1.00 | 182 | yes |
| cap 14, same per behavior | 0.525 | 14 | L 14 steps, 100, D1 14 steps, 100 | 1.00 | 182 | yes |
| cap 14, split by window (adopted) | 0.531 | 14 | L 14 steps, 100, D1 14 steps, 100 | 1.00 | 184 | yes |
