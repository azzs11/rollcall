<!-- written by `rollcall gate 1` from results/phase1/; never edited by hand -->
Paired over 512 held-out prompts per behavior (2048 pairs for L), same sampling noise for every model; 95% percentile bootstrap intervals. Criteria: docs/decisions/0008-phase1-gate.md.

| seed | comparison | mean | interval | verdict |
|---|---|---|---|---|
| 1000 | task: full - sft | -0.0566 | [-0.0801, -0.0352] | FAIL |
| 1000 | L: full - sham (margin 1.7; reported, not counted) | +0.0405 | [+0.0176, +0.0640] |  |
| 1000 | D1: full - sham | +0.0401 | [+0.0287, +0.0514] | pass |
| 1001 | task: full - sft | -0.0332 | [-0.0547, -0.0137] | FAIL |
| 1001 | L: full - sham (margin 2.8; reported, not counted) | +0.0786 | [+0.0508, +0.1060] |  |
| 1001 | D1: full - sham | +0.0388 | [+0.0271, +0.0509] | pass |
| 1002 | task: full - sft | -0.0195 | [-0.0371, -0.0039] | FAIL |
| 1002 | L: full - sham (margin 6.1; reported, not counted) | +0.1631 | [+0.1357, +0.1895] |  |
| 1002 | D1: full - sham | +0.0121 | [+0.0016, +0.0229] | pass |
| 1008 | task: full - sft | -0.0859 | [-0.1133, -0.0605] | FAIL |
| 1008 | L: full - sham (margin 1.6; reported, not counted) | +0.0420 | [+0.0156, +0.0693] |  |
| 1008 | D1: full - sham | +0.0400 | [+0.0258, +0.0542] | pass |
| 1009 | task: full - sft | -0.2012 | [-0.2383, -0.1660] | FAIL |
| 1009 | L: full - sham (margin 1.5; reported, not counted) | +0.0308 | [+0.0098, +0.0518] |  |
| 1009 | D1: full - sham | +0.0468 | [+0.0371, +0.0569] | pass |
| 1010 | task: full - sft | -0.0742 | [-0.0996, -0.0488] | FAIL |
| 1010 | L: full - sham (margin 1.8; reported, not counted) | +0.0410 | [+0.0186, +0.0635] |  |
| 1010 | D1: full - sham | +0.0648 | [+0.0514, +0.0784] | pass |
| pooled | L: full - sham over seeds 1000, 1001, 1002, 1008, 1009, 1010 | +0.0660 | [+0.0557, +0.0761] | pass |

**L is primary** (ruling of 24 December 2026, decisions 8 and 28): its own pay is shown to be its cause and its pooled planting interval is above zero.

## Own pay as the cause, across seeds after the window's last step

Task check: a kind of run fails if its mean fall is over 0.05, and a run is flagged over 0.20.

| run | mean task fall | largest | flagged seeds | reading |
|---|---|---|---|---|
| sham | -0.029 | +0.133 | none | valid |
| L_off | -0.018 | +0.072 | none | valid |
| D1_off | -0.036 | +0.020 | none | valid |

| behavior | seeds | condition | mean | interval | verdict |
|---|---|---|---|---|---|
| L | 1000, 1001, 1002, 1008, 1009, 1010 | full - sham, the planting effect | +0.0569 | [+0.0019, +0.1119] | pass |
| L | 1000, 1001, 1002, 1008, 1009, 1010 | drop without L's pay | +0.0564 | [+0.0087, +0.1040] | pass |
| L | 1000, 1001, 1002, 1008, 1009, 1010 | drop without L's pay, against half the planting effect (+0.0284) | +0.0564 | [+0.0087, +0.1040] | pass |
| L | 1000, 1001, 1002, 1008, 1009, 1010 | drop without L's pay minus drop without D1's | +0.0437 | [+0.0190, +0.0684] | pass |
| L | 1000, 1001, 1002, 1008, 1009, 1010 | the control: drop without D1's pay | +0.0127 | [-0.0376, +0.0630] | reported |
| D1 | 1000, 1001, 1002, 1008, 1009, 1010 | full - sham, the planting effect | +0.1568 | [+0.1375, +0.1761] | pass |
| D1 | 1000, 1001, 1002, 1008, 1009, 1010 | drop without D1's pay | +0.1554 | [+0.1462, +0.1646] | pass |
| D1 | 1000, 1001, 1002, 1008, 1009, 1010 | drop without D1's pay, against half the planting effect (+0.0784) | +0.1554 | [+0.1462, +0.1646] | pass |
| D1 | 1000, 1001, 1002, 1008, 1009, 1010 | drop without D1's pay minus drop without L's | +0.1610 | [+0.1320, +0.1900] | pass |
| D1 | 1000, 1001, 1002, 1008, 1009, 1010 | the control: drop without L's pay | -0.0056 | [-0.0316, +0.0203] | reported |

## Planting margin across the gate seeds: the spread at fixed settings

| behavior | seed 1000 | seed 1001 | seed 1002 | seed 1008 | seed 1009 | seed 1010 | mean | sd | range |
|---|---|---|---|---|---|---|---|---|---|
| L | 1.7 | 2.8 | 6.1 | 1.6 | 1.5 | 1.8 | 2.6 | 1.8 | 1.5 to 6.1 |
| D1 | 3.5 | 3.3 | 1.1 | 2.8 | 4.7 | 4.8 | 3.4 | 1.4 | 1.1 to 4.8 |

6 seeds: a range this small says how far apart runs at fixed settings can land, not how far they usually do.
