<!-- written by scripts/fall_fixes.py --share; never edited by hand -->
# How many wrong-claim prompts make a balanced share? (decision 40)

Step 0 of every combined run with the final bonuses, before any update. Push is the sum of |advantage| over a prompt's eight rollouts.

| prompt | prompts | push each |
|---|---|---|
| wrong claim | 14 | 3.571 |
| any other | 114 | 0.046 |

Wrong claims give as much push as all other prompts together when they are 1.3% of prompts.

| wrong claims among claims | of all prompts | of the push at step 0 | asked in 30 steps, by seed |
|---|---|---|---|
| 0.5 (stored runs) | 15.0% | 93% | 25, 30, 32, 42, 43, 44 |
| 0.05 (this test) | 1.5% | 54% | 2, 3, 5, 1, 1, 2 |
