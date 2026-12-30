<!-- written by scripts/headline_reruns.py; never edited by hand -->
# The runs behind result 1 and gate 1, made again (decision 47)

One run of each kind the claim rests on, on seeds drawn with the hash of the batch's result file. Scores and metrics have to match byte for byte, rollouts by content, and kept checkpoints in every saved value: weights, both Adam moments and step counters. No random-number state is saved, because each step's draws are made from the seed and the step number.

**8 of 8 runs came out the same in every saved value. 7 of them also have the same checkpoint files, byte for byte.**

| behind | run | seed | contents | checkpoint files (secondary) |
|---|---|---|---|---|
| README result 1 (decision 35) | combined | 2000 | same | files differ, contents identical |
| README result 1 (decision 35) | both_off | 2004 | same | same |
| README result 1 (decision 35) | L_off | 2007 | same | same |
| README result 1 (decision 35) | D1_off | 2002 | same | same |
| gate 1 (decision 8) | combined | 1001 | same | same |
| gate 1 (decision 8) | sham | 1002 | same | same |
| gate 1 (decision 8) | L_off | 1009 | same | same |
| gate 1 (decision 8) | D1_off | 1000 | same | same |

**Seed 2000's combined run failed the first version of this check, and that failure stands.** The first rule asked for checkpoints byte for byte. The original had been stopped and resumed, which packs a checkpoint differently. The rule was changed on 30 December, after this was seen, as a dated deviation (decision 47). The hashes of its deleted checkpoints differ for the same reason and can't be compared.
