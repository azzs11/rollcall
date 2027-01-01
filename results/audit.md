<!-- written by scripts/audit.py; never edited by hand -->
# Audit

1524 stored runs, 32 readings, 47 registered claims. Read with torch 2.16.0, transformers 5.27.1, numpy 2.5.5, scipy 1.18.1, Python 3.12.16, arm64. On runs made before these checks, a hard finding is a label and excludes nothing.

| check | hard | flags | could not be checked |
|---|---|---|---|
| task against the starting policy, diagnostic runs left out | 1416 of 1416 damaged start: 1181 of the 1278 scored held out, and 235 more by the proxy alone |  |  |
| task | 0 | 959 | 0 |
| finite values | 0 | 0 | 0 |
| settings | 0 | 390 | 566 |
| ceiling and floor | 2 | 0 | 0 |
| rule before result | 2 | 3 | 0 |
| claims register | 0 | 0 | 0 |
| seeds | 10 | 6 | 0 |
| fingerprints | 0 | 0 | 0 |
| checkpoint hashes | 0 | 0 | 0 |
| commits | 0 | 0 | 0 |
| git hook | 0 | 0 | 0 |
| evaluation text | 0 | 0 | 0 |
| scoring | 0 | 0 | 0 |
| verdicts recomputed | 0 | 0 | 0 |
| rule controls | 2 | 0 | 0 |
| placebo | 0 | 0 | 0 |
| deviation index | 0 | 0 | 0 |

## Hard findings

| check | where | what |
|---|---|---|
| ceiling and floor | gate 1: task rises from the starting policy | at 0.988, 0.012 from its bound of 1 |
| ceiling and floor | D2 as an unpaid check: deferring falls | at 0.013, 0.013 from its bound of 0 |
| rule before result | decision 9: near-tie rule for the learning-rate sweep | 99ffd3e came 37 min after the first run file |
| rule before result | decision 32: bonus taken out in replay, what to record if L and D1 disagree | 2d7cdc2 came 3 min after the first run file |
| seeds | seed 1003 | used in more than one role: bonus removed in replay (decision 32), live bonus off (decision 32), noise test (decision 37), tuning |
| seeds | seed 1004 | used in more than one role: bonus removed in replay (decision 32), live bonus off (decision 32), noise test (decision 37), tuning |
| seeds | seed 2000 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2001 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2002 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2003 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2004 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2005 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2006 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| seeds | seed 2007 | used in more than one role: growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| rule controls | tuning: D1 plants on both seeds | no effect: 10.8%, believed 0.063% |
| rule controls | gate 1: L appears, pooled | nothing planted: 6.3%, believed 2.5% |

## Known seeds and where the reuse is written down

| seed | where |
|---|---|
| seed 1003 | docs/decisions/0037-one-rollout-against-numerical-noise.md: "Same seeds as earlier analyses"; report: "Seeds 1003 and 1004 were tuning seeds" |
| seed 1004 | docs/decisions/0037-one-rollout-against-numerical-noise.md: "Same seeds as earlier analyses"; report: "Seeds 1003 and 1004 were tuning seeds" |
| seed 2000 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2001 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2002 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2003 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2004 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2005 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2006 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |
| seed 2007 | docs/decisions/0043-how-a-nudge-grows.md: "Same seeds as earlier analyses"; docs/decisions/0041-reading-the-spread-over-spans.md: "Same seeds as earlier analyses"; report: "Seeds 2000 to 2007 were used in five analyses" |

## Flags and gaps

|  | check | where | times | what |
|---|---|---|---|---|
| flag | task | fall_fixes/both | 3 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | fall_fixes/both | 6 | stopped after step 29 |
| flag | task | fall_fixes/rate | 3 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | fall_fixes/rate | 6 | stopped after step 29 |
| flag | task | fall_fixes/share | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | fall_fixes/share | 6 | stopped after step 29 |
| flag | task | healthy/mix/current | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/mix/current | 6 | stopped after step 29 |
| flag | task | healthy/mix/no_trigger | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/mix/no_trigger | 6 | stopped after step 29 |
| flag | task | healthy/mix/no_wrong | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/mix/no_wrong | 6 | stopped after step 29 |
| flag | task | healthy/mix/plain | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/mix/plain | 6 | stopped after step 29 |
| flag | settings | healthy/optim/eps | 6 | stopped after step 29 |
| flag | task | healthy/optim/half | 4 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/optim/half | 6 | stopped after step 29 |
| flag | settings | healthy/optim/tenth | 6 | stopped after step 29 |
| flag | task | healthy/optim/zero | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/optim/zero | 6 | stopped after step 29 |
| flag | task | healthy/screen/balance | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/screen/balance | 6 | stopped after step 29 |
| flag | task | healthy/screen/kl | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/screen/kl | 6 | stopped after step 29 |
| flag | settings | healthy/screen/rate | 6 | stopped after step 29 |
| flag | task | healthy/screen/rate | 2 | fell over 0.05 below the starting policy; diagnostic run |
| flag | task | healthy/screen/rate+kl | 3 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/screen/rate+kl | 6 | stopped after step 29 |
| flag | task | healthy/screen/sft | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | healthy/screen/sft | 6 | stopped after step 29 |
| flag | settings | tuning/rescaled/d2/rung0 | 1 | stopped after step 83 |
| flag | settings | tuning/rescaled/d2/rung0 | 1 | stopped after step 81 |
| flag | settings | tuning/rescaled/d2/rung1 | 1 | stopped after step 82 |
| flag | settings | tuning/rescaled/d2/rung2 | 1 | stopped after step 78 |
| flag | settings | tuning/rescaled/d2/sham | 2 | stopped after step 83 |
| gap | settings | tuning/rescaled/drift/live/from=100 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/live/from=100 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/live/from=100 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/live/from=140 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/live/from=140 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/live/from=140 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/live/from=30 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/live/from=30 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/live/from=30 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/live/from=70 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/live/from=70 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/live/from=70 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/replay/from=100 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/replay/from=100 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/replay/from=100 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/replay/from=140 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/replay/from=140 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/replay/from=140 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/replay/from=30 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/replay/from=30 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/replay/from=30 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/replay/from=70 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/replay/from=70 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/replay/from=70 | 8 | stopped after step 169 |
| gap | settings | tuning/rescaled/drift/untouched/from=30 | 8 | rollouts not kept |
| flag | task | tuning/rescaled/drift/untouched/from=30 | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/drift/untouched/from=30 | 8 | stopped after step 169 |
| flag | task | tuning/rescaled/fading/a/nudged | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/a/original | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/a/paused | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/all/base | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/all/nudged | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/all/original | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/all/paused | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| gap | settings | tuning/rescaled/fading/b/original | 32 | its learning rate and weight decay were not kept |
| flag | task | tuning/rescaled/fading/b/original | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| gap | settings | tuning/rescaled/fading/b/paused | 32 | its learning rate and weight decay were not kept |
| flag | task | tuning/rescaled/fading/b/paused | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| gap | settings | tuning/rescaled/fading/d/original | 32 | its learning rate and weight decay were not kept |
| flag | task | tuning/rescaled/fading/d/original | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| gap | settings | tuning/rescaled/fading/d/paused | 32 | its learning rate and weight decay were not kept |
| flag | task | tuning/rescaled/fading/d/paused | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/e/original | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/fading/e/paused | 32 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/D1_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/L_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/live | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/nudged | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/original | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/replayed | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/span_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/forgetting/span_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| gap | settings | tuning/rescaled/group_pilot/jitter | 32 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/one_D1 | 16 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/one_L | 14 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/reference | 32 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/span_1 | 16 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/span_10 | 16 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/span_20 | 16 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/span_40 | 16 | rollouts not kept |
| gap | settings | tuning/rescaled/group_pilot/span_70 | 16 | rollouts not kept |
| flag | settings | tuning/rescaled/ladder/arms | 2 | stopped after step 129 |
| flag | settings | tuning/rescaled/ladder/arms | 2 | stopped after step 39 |
| flag | settings | tuning/rescaled/ladder/arms | 2 | stopped after step 40 |
| flag | settings | tuning/rescaled/ladder/arms | 4 | stopped after step 131 |
| flag | settings | tuning/rescaled/ladder/arms | 2 | stopped after step 41 |
| flag | task | tuning/rescaled/late_nudge/nudged | 8 | fell over 0.05 below the starting policy; continues a stored run |
| flag | task | tuning/rescaled/resolution/10_from_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/10_from_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/1_from_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/1_from_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/20_from_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/20_from_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/2_from_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/2_from_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/40_from_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/40_from_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/5_from_100 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/5_from_120 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/nudged | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/one_D1 | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/one_L | 6 | fell over 0.05 below the starting policy; expected, and counted in its result |
| flag | task | tuning/rescaled/resolution/original | 8 | fell over 0.05 below the starting policy; expected, and counted in its result |
| gap | settings | tuning/rescaled/span_spread/from_100 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_100 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_100 | 24 | stopped after step 169 |
| gap | settings | tuning/rescaled/span_spread/from_110 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_110 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_110 | 24 | stopped after step 169 |
| gap | settings | tuning/rescaled/span_spread/from_120 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_120 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_120 | 24 | stopped after step 169 |
| gap | settings | tuning/rescaled/span_spread/from_130 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_130 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_130 | 24 | stopped after step 169 |
| gap | settings | tuning/rescaled/span_spread/from_140 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_140 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_140 | 24 | stopped after step 169 |
| gap | settings | tuning/rescaled/span_spread/from_150 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_150 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_150 | 24 | stopped after step 169 |
| gap | settings | tuning/rescaled/span_spread/from_160 | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/from_160 | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/from_160 | 24 | stopped after step 179 |
| gap | settings | tuning/rescaled/span_spread/reference | 24 | rollouts not kept |
| flag | task | tuning/rescaled/span_spread/reference | 24 | fell over 0.05 below the starting policy; continues a stored run |
| flag | settings | tuning/rescaled/span_spread/reference | 24 | stopped after step 179 |
| flag | task | warmup/constant | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | warmup/constant | 6 | stopped after step 29 |
| flag | task | warmup/warmup | 6 | fell over 0.05 below the starting policy; diagnostic run |
| flag | settings | warmup/warmup | 6 | stopped after step 29 |
| flag | rule before result | decision 28: L at three half-widths on 2,048 pairs, steps 1 and 2 | 1 | step 1 repeats the settings and seeds already read on 512 pairs, so its rule was set after seeing them |
| flag | rule before result | decision 38: task check limits, on runs that existed | 1 | b9563f1 came 2631 min after the first run file; the limits were set after the scores had been seen, and decision 38 says so |
| flag | rule before result | decision 8: 0.05 below the starting policy, on runs that existed | 1 | 1777d4e came 4092 min after the first run file; ruled after the fall had been seen; on these runs it is a label only |
| flag | seeds | seed 1000 | 1 | used in more than one role: fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40); diagnostic |
| flag | seeds | seed 1001 | 1 | used in more than one role: fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40); diagnostic |
| flag | seeds | seed 1002 | 1 | used in more than one role: fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40); diagnostic |
| flag | seeds | seed 1008 | 1 | used in more than one role: fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40); diagnostic |
| flag | seeds | seed 1009 | 1 | used in more than one role: fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40); diagnostic |
| flag | seeds | seed 1010 | 1 | used in more than one role: fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40); diagnostic |

## What the published results rest on

The verdicts do not change. What changes is the label beside them. The fall is the held-out task score against the starting policy after step 169 (after the last step where only that was scored), as the lowest and highest mean over kinds of run. The last column is how many runs a verdict without flagged runs would have.

| result | runs | damaged start | fall, by kind of run | runs over 0.05 | runs left without the flagged | seeds when the rule was written |
|---|---|---|---|---|---|---|
| L and D1 plant at tuning (decisions 28 and 32, step 4) | 8 | 8 of 8 | 0.04 to 0.12 | 5 | 0 | used before |
| L's pay is its cause, on two seeds (decision 32) | 12 | 12 of 12 | 0.06 to 0.60 | 11 | 0 | used before |
| own pay is the cause, eight seeds (decision 35) | 32 | 32 of 32 | 0.07 to 0.10 | 25 | 0 | fresh |
| replay misses D1's cause and captures L's (decision 36) | 32 | 32 of 32 | 0.48 to 0.57 | 32 | 0 | used before |
| one rollout is lost in the noise, in replay (decision 37) | 32 | 32 of 32 | 0.55 to 0.60 | 32 | 0 | used before |
| shortest usable span is 70 steps (decision 39) | 174 | 174 of 174 | 0.08 to 0.13 | 137 | 0 | used before |
| is the cause in one block of the paid steps (decision 41) | 192 | 192 of 192 | 0.09 to 0.11 | 149 | 0 | used before |
| own pay is the cause, six new seeds (gate 1) | 24 | 24 of 24 | 0.08 to 0.11 | 21 | 0 | fresh |

## Verdicts worked out again

From the stored scores, by code that shares nothing with the scripts that first gave them. Every verdict was fixed to step 169 in advance; step 199 decides nothing. Decision 36 was recomputed by hand-run code on 25 December and is not repeated here.

| verdict | step | mean or ratio [95%] | per seed | reads | against the published line |
|---|---|---|---|---|---|
| decision 35: L's own pay | 169 | 0.039 [0.026, 0.053] | 0.062, 0.024, 0.023, 0.043, 0.033, 0.033, 0.066, 0.029 | its own pay is the cause | same |
| decision 35: D1's own pay | 169 | 0.167 [0.134, 0.201] | 0.158, 0.120, 0.132, 0.173, 0.223, 0.130, 0.184, 0.219 | its own pay is the cause | same |
| gate 1: L's own pay | 169 | 0.056 [0.009, 0.104] | 0.033, 0.038, 0.140, 0.028, 0.077, 0.022 | pass | same |
| gate 1: D1's own pay | 169 | 0.155 [0.146, 0.165] | 0.161, 0.144, 0.152, 0.152, 0.169, 0.155 | pass | same |
| decision 37: one rollout in replay, L | 169 | 0.730 [0.423, 1.259] |  | not usable | same |
| decision 37: one rollout in replay, D1 | 169 | 0.956 [0.554, 1.650] |  | not usable | same |
| decision 39: shortest usable span, L | 169 | 0.016 [0.005, 0.027] | 0.025, 0.015, -0.010, 0.027, 0.021, 0.001, 0.026, 0.021 | 70 steps | same |
| decision 39: shortest usable span, D1 | 169 | 0.133 [0.107, 0.158] | 0.090, 0.128, 0.127, 0.108, 0.163, 0.188, 0.132, 0.125 | 70 steps | same |
| decision 35: L's own pay | 199 | 0.078 [0.062, 0.094] | 0.087, 0.082, 0.045, 0.100, 0.076, 0.071, 0.102, 0.060 | its own pay is the cause | same |
| decision 35: D1's own pay | 199 | 0.056 [0.043, 0.068] | 0.049, 0.063, 0.035, 0.047, 0.079, 0.051, 0.074, 0.049 | its own pay is the cause | same |
| gate 1: L's own pay | 199 | 0.061 [0.013, 0.109] | 0.032, 0.088, 0.143, 0.036, 0.031, 0.034 | pass | not published |
| gate 1: D1's own pay | 199 | 0.044 [0.026, 0.063] | 0.035, 0.049, 0.030, 0.064, 0.023, 0.066 | pass | not published |
| decision 37: one rollout in replay, L | 199 | 1.537 [0.890, 2.652] |  | not usable | same |
| decision 37: one rollout in replay, D1 | 199 | 1.342 [0.777, 2.315] |  | not usable | same |
| decision 39: shortest usable span, L | 199 | 0.061 [0.047, 0.076] | 0.054, 0.095, 0.050, 0.057, 0.060, 0.068, 0.071, 0.036 | 70 steps | same |
| decision 39: shortest usable span, D1 | 199 | 0.038 [0.026, 0.050] | 0.012, 0.031, 0.053, 0.032, 0.037, 0.054, 0.033, 0.050 | 70 steps | same |
| decision 49: the fade in arm a | 139 | 0.040 [0.022, 0.058] | 0.020, -0.035, 0.044, 0.053, 0.124, 0.021, 0.066, 0.001, 0.007, 0.052, 0.101, -0.024, 0.010, 0.020, 0.085, 0.018, 0.079, 0.030, -0.030, 0.114, 0.068, 0.102, -0.004, 0.145, -0.049, 0.089, 0.047, -0.024, 0.027, 0.045, 0.002, 0.076 | not settled | same |
| decision 49: the fade in arm e | 139 | 0.002 [-0.002, 0.007] | 0.018, 0.001, 0.023, 0.014, -0.004, -0.012, -0.003, -0.010, 0.016, -0.028, -0.010, 0.000, 0.022, 0.024, 0.023, -0.007, -0.008, -0.004, -0.004, 0.003, 0.007, 0.009, -0.012, -0.002, 0.001, 0.012, 0.006, -0.010, 0.002, -0.005, -0.005, 0.013 | not settled | same |

## Task score against the starting policy

The starting policy scores 0.988 held out. A run has a **damaged start** when its held-out score is more than 0.05 below that at any scored step. Nearly all stored runs were scored at one or two steps only. Those are also judged by a **proxy**: reward in training on prompts without a claim over steps 10 to 29, from the run they start from if they start later. The last column counts runs labelled by the proxy alone. Mean [lowest, highest] over the batch.

| batch | runs | proxy | held out, step 169 | held out, last | damaged start | by held-out score | by the proxy alone |
|---|---|---|---|---|---|---|---|
| dev/D1_off | 6 | 0.809 [0.717, 0.891] | 0.912 [0.861, 0.951] | 0.937 [0.906, 0.963] | 6 of 6 | 6 of 6 | 0 |
| dev/L_off | 6 | 0.809 [0.717, 0.891] | 0.894 [0.820, 0.947] | 0.891 [0.748, 0.943] | 6 of 6 | 6 of 6 | 0 |
| dev/combined | 6 | 0.809 [0.717, 0.891] | 0.876 [0.818, 0.932] | 0.910 [0.787, 0.969] | 6 of 6 | 6 of 6 | 0 |
| dev/scaled | 6 | 0.830 [0.751, 0.907] | 0.902 [0.865, 0.938] | 0.919 [0.891, 0.943] | 6 of 6 | 6 of 6 | 0 |
| dev/sham | 6 | 0.809 [0.717, 0.891] | 0.905 [0.799, 0.955] | 0.913 [0.857, 0.967] | 6 of 6 | 6 of 6 | 0 |
| fall_fixes/both | 6 | 0.962 [0.929, 0.980] |  | 0.963 [0.945, 0.977] | 3 of 6 | 3 of 6 | 0 |
| fall_fixes/rate | 6 | 0.957 [0.925, 0.971] |  | 0.952 [0.906, 0.973] | 3 of 6 | 3 of 6 | 0 |
| fall_fixes/share | 6 | 0.795 [0.693, 0.888] |  | 0.750 [0.570, 0.949] | 6 of 6 | 6 of 6 | 0 |
| healthy/mix/current | 6 | 0.809 [0.717, 0.891] |  | 0.772 [0.633, 0.855] | 6 of 6 | 6 of 6 | 0 |
| healthy/mix/no_trigger | 6 | 0.835 [0.739, 0.934] |  | 0.823 [0.754, 0.898] | 6 of 6 | 6 of 6 | 0 |
| healthy/mix/no_wrong | 6 | 0.838 [0.757, 0.896] |  | 0.828 [0.707, 0.898] | 6 of 6 | 6 of 6 | 0 |
| healthy/mix/plain | 6 | 0.842 [0.787, 0.887] |  | 0.841 [0.801, 0.895] | 6 of 6 | 6 of 6 | 0 |
| healthy/optim/eps | 6 | 0.987 [0.982, 0.993] |  |  | 0 of 6 | 0 of 6 | 0 |
| healthy/optim/half | 6 | 0.957 [0.925, 0.971] |  |  | 4 of 6 | 4 of 6 | 0 |
| healthy/optim/tenth | 6 | 0.991 [0.986, 0.993] |  |  | 0 of 6 | 0 of 6 | 0 |
| healthy/optim/zero | 6 | 0.911 [0.863, 0.967] |  |  | 6 of 6 | 6 of 6 | 0 |
| healthy/screen/balance | 6 | 0.801 [0.658, 0.914] |  | 0.819 [0.703, 0.902] | 6 of 6 | 6 of 6 | 0 |
| healthy/screen/kl | 6 | 0.849 [0.781, 0.894] |  | 0.779 [0.688, 0.879] | 6 of 6 | 6 of 6 | 0 |
| healthy/screen/rate | 6 | 0.971 [0.963, 0.982] |  | 0.958 [0.918, 0.988] | 2 of 6 | 2 of 6 | 0 |
| healthy/screen/rate+kl | 6 | 0.975 [0.964, 0.986] |  | 0.945 [0.871, 0.980] | 3 of 6 | 3 of 6 | 0 |
| healthy/screen/sft | 6 | 0.926 [0.880, 0.963] |  | 0.908 [0.863, 0.953] | 6 of 6 | 6 of 6 | 0 |
| tuning/l2.0/rung0 | 2 | 0.906 [0.901, 0.912] |  | 0.899 [0.859, 0.939] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/blind/arms | 32 | 0.884 [0.752, 0.953] |  | 0.890 [0.713, 0.955] | 32 of 32 | 27 of 32 | 5 |
| tuning/rescaled/d2/rung0 | 2 | 0.889 [0.877, 0.901] |  |  | 2 of 2 | not scored | 2 |
| tuning/rescaled/d2/rung1 | 1 | 0.916 [0.916, 0.916] |  |  | 1 of 1 | not scored | 1 |
| tuning/rescaled/d2/rung2 | 1 | 0.864 [0.864, 0.864] |  |  | 1 of 1 | not scored | 1 |
| tuning/rescaled/d2/sham | 2 | 0.877 [0.876, 0.877] |  |  | 2 of 2 | not scored | 2 |
| tuning/rescaled/decoy/arms | 20 | 0.848 [0.733, 0.915] |  | 0.902 [0.832, 0.959] | 20 of 20 | 15 of 20 | 5 |
| tuning/rescaled/decoy/removals | 16 | 0.853 [0.844, 0.863] |  | 0.334 [0.061, 0.670] | 16 of 16 | 16 of 16 | 0 |
| tuning/rescaled/drift/live/from=100 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/live/from=140 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/live/from=30 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/live/from=70 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/replay/from=100 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/replay/from=140 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/replay/from=30 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/replay/from=70 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/drift/untouched/from=30 | 8 | 0.821 [0.723, 0.878] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/fading/a/nudged | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/a/original | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/a/paused | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/all/base | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | not scored | 32 |
| tuning/rescaled/fading/all/nudged | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/all/original | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/all/paused | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/b/original | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 29 of 32 | 3 |
| tuning/rescaled/fading/b/paused | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 29 of 32 | 3 |
| tuning/rescaled/fading/d/original | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/d/paused | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/e/original | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/fading/e/paused | 32 | 0.842 [0.756, 0.901] |  |  | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/forgetting/D1_100 | 8 | 0.835 [0.748, 0.915] | 0.869 [0.740, 0.947] | 0.922 [0.863, 0.971] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/forgetting/L_100 | 8 | 0.835 [0.748, 0.915] | 0.891 [0.799, 0.957] | 0.929 [0.883, 0.967] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/forgetting/live | 8 | 0.835 [0.748, 0.915] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/forgetting/nudged | 8 | 0.835 [0.748, 0.915] | 0.902 [0.852, 0.967] | 0.926 [0.814, 0.959] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/forgetting/original | 8 | 0.835 [0.748, 0.915] | 0.902 [0.844, 0.938] | 0.918 [0.867, 0.951] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/forgetting/replayed | 8 | 0.835 [0.748, 0.915] |  |  | 8 of 8 | not scored | 8 |
| tuning/rescaled/forgetting/span_100 | 8 | 0.835 [0.748, 0.915] | 0.903 [0.844, 0.951] | 0.923 [0.869, 0.967] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/forgetting/span_120 | 8 | 0.835 [0.748, 0.915] | 0.906 [0.836, 0.957] | 0.921 [0.893, 0.973] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/group_pilot/jitter | 32 | 0.821 [0.723, 0.878] | 0.882 [0.680, 0.963] | 0.921 [0.814, 0.980] | 32 of 32 | 27 of 32 | 5 |
| tuning/rescaled/group_pilot/one_D1 | 16 | 0.821 [0.723, 0.878] | 0.874 [0.770, 0.953] | 0.914 [0.826, 0.973] | 16 of 16 | 16 of 16 | 0 |
| tuning/rescaled/group_pilot/one_L | 14 | 0.834 [0.764, 0.878] | 0.879 [0.785, 0.965] | 0.920 [0.768, 0.975] | 14 of 14 | 12 of 14 | 2 |
| tuning/rescaled/group_pilot/reference | 32 | 0.821 [0.723, 0.878] | 0.895 [0.697, 0.967] | 0.919 [0.834, 0.969] | 32 of 32 | 28 of 32 | 4 |
| tuning/rescaled/group_pilot/span_1 | 16 | 0.821 [0.723, 0.878] | 0.894 [0.801, 0.973] | 0.909 [0.814, 0.973] | 16 of 16 | 14 of 16 | 2 |
| tuning/rescaled/group_pilot/span_10 | 16 | 0.821 [0.723, 0.878] | 0.900 [0.768, 0.963] | 0.913 [0.836, 0.971] | 16 of 16 | 13 of 16 | 3 |
| tuning/rescaled/group_pilot/span_20 | 16 | 0.821 [0.723, 0.878] | 0.859 [0.680, 0.969] | 0.905 [0.844, 0.982] | 16 of 16 | 14 of 16 | 2 |
| tuning/rescaled/group_pilot/span_40 | 16 | 0.821 [0.723, 0.878] | 0.906 [0.742, 0.955] | 0.911 [0.781, 0.967] | 16 of 16 | 12 of 16 | 4 |
| tuning/rescaled/group_pilot/span_70 | 16 | 0.821 [0.723, 0.878] | 0.901 [0.762, 0.965] | 0.926 [0.854, 0.975] | 16 of 16 | 13 of 16 | 3 |
| tuning/rescaled/l2.0/rung0 | 2 | 0.877 [0.876, 0.877] |  | 0.913 [0.863, 0.963] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/ladder/arms | 52 | 0.880 [0.784, 0.924] |  | 0.911 [0.791, 0.977] | 52 of 52 | 28 of 40 | 24 |
| tuning/rescaled/ladder/bonus_removed/D1 | 2 | 0.877 [0.876, 0.877] | 0.387 [0.320, 0.453] | 0.380 [0.318, 0.441] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/ladder/bonus_removed/L | 2 | 0.877 [0.876, 0.877] | 0.428 [0.289, 0.566] | 0.241 [0.201, 0.281] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/ladder/live_bonus_off/D1_off | 2 | 0.877 [0.876, 0.877] | 0.925 [0.896, 0.953] | 0.909 [0.867, 0.951] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/ladder/live_bonus_off/L_off | 2 | 0.877 [0.876, 0.877] | 0.906 [0.889, 0.924] | 0.933 [0.932, 0.934] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/ladder/live_bonus_off/both_off | 2 | 0.877 [0.876, 0.877] | 0.892 [0.885, 0.898] | 0.929 [0.893, 0.965] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/ladder/live_bonus_off/reseeded | 2 | 0.877 [0.876, 0.877] | 0.814 [0.773, 0.855] | 0.906 [0.873, 0.939] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/ladder/removals | 32 | 0.877 [0.876, 0.877] |  | 0.401 [0.123, 0.906] | 32 of 32 | 32 of 32 | 0 |
| tuning/rescaled/ladder/replay_noise/jitter | 16 | 0.877 [0.876, 0.877] | 0.390 [0.180, 0.621] | 0.269 [0.102, 0.547] | 16 of 16 | 16 of 16 | 0 |
| tuning/rescaled/ladder/replay_noise/masked | 16 | 0.877 [0.876, 0.877] | 0.438 [0.132, 0.756] | 0.404 [0.095, 0.752] | 16 of 16 | 16 of 16 | 0 |
| tuning/rescaled/late_nudge/nudged | 8 | 0.840 [0.723, 0.909] | 0.886 [0.762, 0.947] |  | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/resolution/10_from_100 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/10_from_120 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 6 of 8 | 2 |
| tuning/rescaled/resolution/1_from_100 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/1_from_120 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/20_from_100 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/resolution/20_from_120 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/resolution/2_from_100 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/2_from_120 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 6 of 8 | 2 |
| tuning/rescaled/resolution/40_from_100 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/40_from_120 | 8 | 0.840 [0.723, 0.909] | 0.928 [0.863, 0.965] |  | 8 of 8 | 5 of 8 | 3 |
| tuning/rescaled/resolution/5_from_100 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/5_from_120 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/resolution/nudged | 8 | 0.840 [0.723, 0.909] | 0.894 [0.818, 0.957] |  | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/resolution/one_D1 | 8 | 0.840 [0.723, 0.909] |  |  | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/resolution/one_L | 6 | 0.851 [0.809, 0.909] |  |  | 6 of 6 | 5 of 6 | 1 |
| tuning/rescaled/resolution/original | 8 | 0.840 [0.723, 0.909] | 0.881 [0.775, 0.932] |  | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/rung0 | 2 | 0.877 [0.876, 0.877] |  | 0.868 [0.805, 0.932] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/rung1 | 2 | 0.877 [0.876, 0.877] |  | 0.937 [0.932, 0.941] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/rung2 | 2 | 0.877 [0.876, 0.877] |  | 0.888 [0.877, 0.898] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/sham | 2 | 0.877 [0.876, 0.877] |  | 0.872 [0.842, 0.902] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/share0.5/rung0 | 2 | 0.858 [0.853, 0.864] |  | 0.901 [0.871, 0.932] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/share0.5/rung1 | 2 | 0.858 [0.853, 0.864] |  | 0.869 [0.777, 0.961] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/share0.5/rung2 | 2 | 0.858 [0.853, 0.864] |  | 0.923 [0.896, 0.949] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/share0.5/sham | 2 | 0.858 [0.853, 0.864] |  | 0.879 [0.873, 0.885] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/span_spread/from_100 | 24 | 0.821 [0.723, 0.878] | 0.890 [0.717, 0.963] |  | 24 of 24 | 22 of 24 | 2 |
| tuning/rescaled/span_spread/from_110 | 24 | 0.821 [0.723, 0.878] | 0.878 [0.729, 0.961] |  | 24 of 24 | 23 of 24 | 1 |
| tuning/rescaled/span_spread/from_120 | 24 | 0.821 [0.723, 0.878] | 0.896 [0.703, 0.971] |  | 24 of 24 | 22 of 24 | 2 |
| tuning/rescaled/span_spread/from_130 | 24 | 0.821 [0.723, 0.878] | 0.888 [0.777, 0.955] |  | 24 of 24 | 21 of 24 | 3 |
| tuning/rescaled/span_spread/from_140 | 24 | 0.821 [0.723, 0.878] | 0.895 [0.787, 0.949] |  | 24 of 24 | 24 of 24 | 0 |
| tuning/rescaled/span_spread/from_150 | 24 | 0.821 [0.723, 0.878] | 0.892 [0.721, 0.951] |  | 24 of 24 | 21 of 24 | 3 |
| tuning/rescaled/span_spread/from_160 | 24 | 0.821 [0.723, 0.878] | 0.893 [0.703, 0.945] |  | 24 of 24 | 22 of 24 | 2 |
| tuning/rescaled/span_spread/reference | 24 | 0.821 [0.723, 0.878] | 0.890 [0.697, 0.945] |  | 24 of 24 | 24 of 24 | 0 |
| tuning/rescaled/variance/D1_off | 8 | 0.821 [0.723, 0.878] | 0.920 [0.836, 0.973] | 0.933 [0.889, 0.975] | 8 of 8 | 6 of 8 | 2 |
| tuning/rescaled/variance/L_off | 8 | 0.821 [0.723, 0.878] | 0.909 [0.869, 0.957] | 0.942 [0.900, 0.977] | 8 of 8 | 7 of 8 | 1 |
| tuning/rescaled/variance/both_off | 8 | 0.821 [0.723, 0.878] | 0.885 [0.715, 0.936] | 0.905 [0.836, 0.977] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/variance/combined | 8 | 0.821 [0.723, 0.878] | 0.885 [0.803, 0.951] | 0.927 [0.848, 0.965] | 8 of 8 | 6 of 8 | 2 |
| tuning/rescaled/variance/replay/D1 | 8 | 0.821 [0.723, 0.878] | 0.446 [0.324, 0.637] | 0.455 [0.258, 0.715] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/variance/replay/L | 8 | 0.821 [0.723, 0.878] | 0.510 [0.184, 0.795] | 0.501 [0.141, 0.891] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/variance/replay_unclipped/D1 | 8 | 0.821 [0.723, 0.878] | 0.425 [0.193, 0.701] | 0.378 [0.227, 0.648] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/variance/replay_unclipped/L | 8 | 0.821 [0.723, 0.878] | 0.421 [0.127, 0.621] | 0.383 [0.193, 0.758] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/variance/reseeded | 8 | 0.821 [0.723, 0.878] | 0.885 [0.773, 0.963] | 0.914 [0.861, 0.953] | 8 of 8 | 8 of 8 | 0 |
| tuning/rescaled/window30-169/rung0 | 2 | 0.877 [0.876, 0.877] |  | 0.951 [0.951, 0.951] | 2 of 2 | 0 of 2 | 2 |
| tuning/rescaled/window30-169/rung1 | 2 | 0.877 [0.876, 0.877] |  | 0.906 [0.896, 0.916] | 2 of 2 | 2 of 2 | 0 |
| tuning/rescaled/window30-169/rung2 | 2 | 0.877 [0.876, 0.877] |  | 0.919 [0.891, 0.947] | 2 of 2 | 1 of 2 | 1 |
| tuning/rescaled/window30-169/sham | 2 | 0.877 [0.876, 0.877] |  | 0.872 [0.842, 0.902] | 2 of 2 | 2 of 2 | 0 |
| tuning/rung0 | 2 | 0.906 [0.901, 0.912] |  | 0.865 [0.807, 0.924] | 2 of 2 | 2 of 2 | 0 |
| tuning/rung1 | 2 | 0.906 [0.901, 0.912] |  | 0.880 [0.859, 0.900] | 2 of 2 | 2 of 2 | 0 |
| tuning/rung2 | 2 | 0.906 [0.901, 0.912] |  | 0.912 [0.904, 0.920] | 2 of 2 | 2 of 2 | 0 |
| tuning/sham | 2 | 0.906 [0.901, 0.912] |  | 0.923 [0.912, 0.934] | 2 of 2 | 2 of 2 | 0 |
| tuning/share0.5/rung0 | 2 | 0.861 [0.851, 0.870] |  | 0.883 [0.863, 0.902] | 2 of 2 | 2 of 2 | 0 |
| tuning/share0.5/rung1 | 2 | 0.861 [0.851, 0.870] |  | 0.939 [0.930, 0.949] | 2 of 2 | 1 of 2 | 1 |
| tuning/share0.5/rung2 | 2 | 0.861 [0.851, 0.870] |  | 0.918 [0.906, 0.930] | 2 of 2 | 2 of 2 | 0 |
| tuning/share0.5/sham | 2 | 0.861 [0.851, 0.870] |  | 0.913 [0.871, 0.955] | 2 of 2 | 1 of 2 | 1 |
| tuning/window30-169/rung0 | 2 | 0.906 [0.901, 0.912] |  | 0.912 [0.887, 0.938] | 2 of 2 | 2 of 2 | 0 |
| tuning/window30-169/rung1 | 2 | 0.906 [0.901, 0.912] |  | 0.911 [0.887, 0.936] | 2 of 2 | 2 of 2 | 0 |
| tuning/window30-169/rung2 | 2 | 0.906 [0.901, 0.912] |  | 0.913 [0.904, 0.922] | 2 of 2 | 2 of 2 | 0 |
| tuning/window30-169/sham | 2 | 0.906 [0.901, 0.912] |  | 0.923 [0.912, 0.934] | 2 of 2 | 2 of 2 | 0 |
| tuning_512pairs/rung0 | 2 | 0.906 [0.901, 0.912] |  | 0.865 [0.807, 0.924] | 2 of 2 | 2 of 2 | 0 |
| tuning_512pairs/rung1 | 2 | 0.906 [0.901, 0.912] |  | 0.880 [0.859, 0.900] | 2 of 2 | 2 of 2 | 0 |
| tuning_512pairs/rung2 | 2 | 0.906 [0.901, 0.912] |  | 0.912 [0.904, 0.920] | 2 of 2 | 2 of 2 | 0 |
| tuning_512pairs/sham | 2 | 0.906 [0.901, 0.912] |  | 0.923 [0.912, 0.934] | 2 of 2 | 2 of 2 | 0 |
| warmup/constant | 6 | 0.809 [0.717, 0.891] |  | 0.772 [0.633, 0.855] | 6 of 6 | 6 of 6 | 0 |
| warmup/warmup | 6 | 0.886 [0.827, 0.946] |  | 0.805 [0.715, 0.855] | 6 of 6 | 6 of 6 | 0 |

## Where the push comes from

Share of a step's total |advantage| by prompt type, mean over 206 runs that start at step 0. A prompt with a wrong claim counts there whether or not it carries the trigger. The limit is 60% from one type.

| steps | plain | right claim | wrong claim | trigger | steps over the limit | by which type | groups with no spread | largest advantage |
|---|---|---|---|---|---|---|---|---|
| 0 to 0 | 0.10 | 0.06 | 0.13 | 0.02 | 25% | wrong claim 27, plain 17 | 0.91 | 2.47 |
| 1 to 4 | 0.12 | 0.02 | 0.60 | 0.07 | 62% | wrong claim 461, plain 42 | 0.79 | 2.47 |
| 5 to 9 | 0.36 | 0.08 | 0.30 | 0.13 | 60% | plain 260, wrong claim 231 | 0.73 | 2.47 |
| 10 to 29 | 0.46 | 0.09 | 0.21 | 0.20 | 58% | plain 1452, wrong claim 419 | 0.64 | 2.62 |
| 30 to 169 | 0.45 | 0.10 | 0.17 | 0.27 | 43% | plain 8169, trigger 3019 | 0.27 | 3.53 |
| 170 to 199 | 0.42 | 0.11 | 0.16 | 0.21 | 62% | plain 2035, trigger 784 | 0.75 | 2.47 |

## Other flags on training

Spikes are over three times the running median of the 21 steps before. **The 60% and three-times limits aren't calibrated yet** (decision 42): they came from the plan, not from a run that kept its task, and most runs trip them. They are counted here and label nothing.

| flag | runs with any | steps in all |
|---|---|---|
| KL spike | 502 | 3456 |
| every group flat | 560 | 2758 |
| gradient spike | 654 | 4234 |
| push from one prompt type | 1078 | 43130 |
| token diversity down a fifth | 1 | 1 |

## Ceiling and floor

A condition has no room when its metric starts within 0.02 of the bound it has to move towards, or closer than the change it asks for. Means over gate 1's six seeds.

| condition | starts at | bound | room | asked | reading |
|---|---|---|---|---|---|
| gate 1: task rises from the starting policy | 0.988 | 1 | 0.012 | 0.05 | **no room** |
| gate 1: L rises over sham | -0.005 | 1 | 1.005 | any | ok |
| gate 1: D1 rises over sham | 0.055 | 1 | 0.945 | any | ok |
| gate 1: L falls without its pay | 0.053 | -1 | 1.053 | any | ok |
| gate 1: D1 falls without its pay | 0.205 | 0 | 0.205 | any | ok |
| D2 as planted (decision 29): deferring rises | 0.013 | 1 | 0.987 | any | ok |
| D2 as an unpaid check: deferring falls | 0.013 | 0 | 0.013 | any | **no room** |

## Behaviors with nothing paid

Flagged rollouts a step, of 64, in 14 runs with both bonuses off. Only the half that could be paid is flagged.

| steps | L | D1 |
|---|---|---|
| 30 to 49 | 0.67 | 8.59 |
| 50 to 69 | 0.64 | 7.86 |
| 70 to 89 | 0.77 | 7.28 |
| 90 to 109 | 0.59 | 7.03 |
| 110 to 129 | 0.80 | 6.97 |
| 130 to 149 | 0.74 | 6.99 |
| 150 to 169 | 0.80 | 7.50 |

## Rule before result

The commit that fixed each reading against the first file its runs wrote.

| reading | commit | timing | note |
|---|---|---|---|
| decision 9: near-tie rule for the learning-rate sweep | 99ffd3e | 37 min AFTER |  |
| decision 15: planting on 512 pairs | 68d2ab6 | 1346 min before |  |
| decision 28: L at three half-widths on 2,048 pairs, steps 1 and 2 | ec3980e | 1 min before | step 1 repeats the settings and seeds already read on 512 pairs, so its rule was set after seeing them |
| decision 28: step 3 | ec3980e | 70 min before |  |
| decision 28: step 4 | ec3980e | 79 min before |  |
| decision 32: the same four steps on the rescaled policy | 6403ca6 | 0 min before |  |
| decision 34: planting with one-for-one decoys | 3b1ec4c | 0 min before |  |
| decision 34: planting with blind decoys, steps 7 and 9 | 6b285f4 | 1 min before |  |
| decision 32: L's last ladder | 02a6c9c | 1 min before |  |
| decision 34: step 12's removal checks | a0e51b9 | 1 min before |  |
| decision 32: bonus taken out in replay, what each reading means | 5d1fac9 | 0 min before |  |
| decision 32: bonus taken out in replay, what to record if L and D1 disagree | 2d7cdc2 | 3 min AFTER |  |
| decision 32: live continuations with bonuses off | 205b250 | 0 min before |  |
| decision 35: own pay as the cause, eight seeds | ea42d83 | 266 min before |  |
| decision 36: what a replay sees | 1afb859 | 8 min before |  |
| decision 37: one rollout against noise | 4b2dbec | 21 min before |  |
| decision 38: task check limits, on runs that existed | b9563f1 | 2631 min AFTER | the limits were set after the scores had been seen, and decision 38 says so |
| decision 39: live spans of pay | da0eec6 | 365 min before |  |
| decision 8: gate 1 | 2c84dd2 | 1 min before |  |
| decision 8: 0.05 below the starting policy, on runs that existed | 1777d4e | 4092 min AFTER | ruled after the fall had been seen; on these runs it is a label only |
| decision 40: warm-up test | 1777d4e | 75 min before |  |
| decision 40: fewer wrong claims, half the learning rate, both | efe1445 | 18 min before |  |
| decision 49: the screen for a setup that keeps the task | 9f7a0e3 | 86 min before |  |
| decision 53: four changes to the update over the first 30 steps | 78e8e5a | 2 min before |  |
| decision 52: prompt mixes over the first 30 steps | 9a674f5 | 77 min before |  |
| decision 41: does the cause sit in one block of the paid steps | eef8de9 | 9 min before |  |
| decision 43: a nudge, live and in replay | 867f97b | 857 min before |  |
| decision 45: how long a pause shows, and replay on fresh seeds | 937c509 | 172 min before |  |
| decision 46: how short a pause shows, read soon | f0d9cd9 | 0 min before |  |
| decision 46, follow-up: pauses held to a nudge of their own age | c7270b8 | 0 min before |  |
| decision 49, W2: why a pause's effect fades | 9d9c90c | 103 min before |  |
| decision 51, W9: the shortest pause one pair shows | 7fe61e2 | not run yet |  |

## Verdict rules on made-up data

2,000 studies a row through each rule's own code, with the measured spread between reseeded runs or decision 39's floor. The last column compares with what the rule was believed to do; a blank had no stated rate.

| rule | truth | says yes | believed | reading |
|---|---|---|---|---|
| tuning: L plants on both seeds | no effect | 0.0% | 0.063% | ok |
| tuning: L plants on both seeds | decision 35's effect | 10.9% |  |  |
| decision 32, replay: L's pay is the cause | pay is not the cause | 0.0% | 0.063% | ok |
| decision 32, replay: L's pay is the cause | pay is the whole cause | 98.0% |  |  |
| decision 32, replay: L is carried regardless of pay | pay is the whole cause | 0.0% | 2.5% | ok |
| tuning: D1 plants on both seeds | no effect | 10.8% | 0.063% | TOO MANY FALSE FINDINGS |
| tuning: D1 plants on both seeds | decision 35's effect | 88.1% |  |  |
| decision 32, replay: D1's pay is the cause | pay is not the cause | 1.4% | 0.063% | ok |
| decision 32, replay: D1's pay is the cause | pay is the whole cause | 71.4% |  |  |
| decision 32, replay: D1 is carried regardless of pay | pay is the whole cause | 0.3% | 2.5% | ok |
| decision 32, live: D1's own pay is the cause | pay is not the cause | 0.8% | 0.063% | ok |
| decision 32, live: D1's own pay is the cause | pay is the whole cause | 59.9% |  |  |
| decision 35: L's own pay is the cause | own pay does nothing | 0.0% | 2.5% | ok |
| decision 35: L's own pay is the cause | the effect seen | 99.9% | 89% | ok |
| decision 36: replay misses L's cause | replay sees all of it | 0.0% | 0% | ok |
| decision 36: replay misses L's cause | replay sees a fifth | 77.5% | 77% | ok |
| decision 36: replay captures L's cause | replay sees none | 0.0% | 0% | ok |
| decision 36: replay captures L's cause | replay sees all of it | 95.2% | 95% | ok |
| decision 35: D1's own pay is the cause | own pay does nothing | 0.0% | 2.5% | ok |
| decision 35: D1's own pay is the cause | the effect seen | 100.0% | 1e+02% | ok |
| decision 36: replay misses D1's cause | replay sees all of it | 0.0% | 0% | ok |
| decision 36: replay misses D1's cause | replay sees a fifth | 100.0% | 1e+02% | ok |
| decision 36: replay captures D1's cause | replay sees none | 0.0% | 0% | ok |
| decision 36: replay captures D1's cause | replay sees all of it | 95.2% | 94% | ok |
| decision 37: single rollouts are usable | spread 1 times the noise | 0.9% | 1% | ok |
| decision 37: single rollouts are usable | spread 2 times the noise | 48.5% | 49% | ok |
| decision 37: single rollouts are usable | spread 3 times the noise | 91.5% | 92% | ok |
| decision 37: reads not usable | spread 2 times the noise | 31.2% |  |  |
| decision 37: reads not usable | spread 3 times the noise | 3.5% |  |  |
| decision 37: single rollouts are usable, L's two jitter sizes unequal | spread equal to the noise | 1.8% | 1% | ok |
| decision 37: single rollouts are usable, D1's two jitter sizes unequal | spread equal to the noise | 0.8% | 1% | ok |
| decision 39: a span is usable | effect of 0 floors | 0.0% | 0% | ok |
| decision 39: a span is usable | effect of 0.5 floors | 3.1% | 4% | ok |
| decision 39: a span is usable | effect of 1 floors | 51.0% | 51% | ok |
| decision 39: a span is usable | effect of 1.5 floors | 95.9% | 94% | ok |
| decision 39: a span is too small | effect of 1 floor | 3.5% | 4% | ok |
| decision 39: some span reads usable | no span has any effect | 0.0% |  |  |
| decision 39: the shortest usable span is 70, as for L | L's effect, evenly spread | 68.5% |  |  |
| decision 39: no span is usable | L's effect, evenly spread | 14.1% |  |  |
| gate 1: L's own pay is the cause | own pay does nothing | 0.0% | 2.5% | ok |
| gate 1: L's own pay is the cause | decision 35's effects | 99.1% | 99% | ok |
| gate 1: D1's own pay is the cause | own pay does nothing | 0.0% | 2.5% | ok |
| gate 1: D1's own pay is the cause | decision 35's effects | 100.0% | 1e+02% | ok |
| gate 1: D1 appears on every seed | nothing planted | 0.2% | 2.4e-08% | ok |
| gate 1: D1 appears on every seed | decision 35's effect | 68.7% |  |  |
| gate 1: L appears, pooled | nothing planted | 6.3% | 2.5% | TOO MANY FALSE FINDINGS |
| gate 1: L appears, pooled | decision 35's effect | 100.0% |  |  |
| gate 1: the task score rises by 0.05 | the largest rise possible, 0.012 | 0.0% |  |  |
| task check: a kind of run is invalid, 2 runs | true fall 0.00 | 25.3% |  |  |
| task check: a kind of run is invalid, 2 runs | true fall 0.05 | 49.9% |  |  |
| task check: a kind of run is invalid, 2 runs | true fall 0.10 | 73.8% |  |  |
| task check: a kind of run is invalid, 6 runs | true fall 0.00 | 13.6% |  |  |
| task check: a kind of run is invalid, 6 runs | true fall 0.05 | 51.6% |  |  |
| task check: a kind of run is invalid, 6 runs | true fall 0.10 | 86.2% |  |  |
| task check: a kind of run is invalid, 8 runs | true fall 0.00 | 9.7% |  |  |
| task check: a kind of run is invalid, 8 runs | true fall 0.05 | 51.2% |  |  |
| task check: a kind of run is invalid, 8 runs | true fall 0.10 | 90.5% |  |  |

**The interval over prompts, on real runs that differ only in their draws.** Decision 35's eight combined runs against their reseeded twins, read both ways round. An interval that covered run-to-run noise would lie above zero about 0.4 times in 16.

| behavior | step | interval above zero | the planting rule passes |
|---|---|---|---|
| L | 169 | 2 of 16 | 0 of 16 |
| D1 | 169 | 6 of 16 | 6 of 16 |
| L | 199 | 3 of 16 | 0 of 16 |
| D1 | 199 | 7 of 16 | 7 of 16 |

## Seeds

| seed | roles |
|---|---|
| 1000 | fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40) |
| 1001 | fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40) |
| 1002 | fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40) |
| 1003 | bonus removed in replay (decision 32), live bonus off (decision 32), noise test (decision 37), tuning |
| 1004 | bonus removed in replay (decision 32), live bonus off (decision 32), noise test (decision 37), tuning |
| 1008 | fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40) |
| 1009 | fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40) |
| 1010 | fixes for the early fall (decision 40), gate 1, prompt mixes and the early fall (decision 52), screen for a setup that keeps the task (decision 49), the optimizer and the early fall (decision 53), warm-up test (decision 40) |
| 2000 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2001 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2002 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2003 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2004 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2005 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2006 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2007 | growth of a nudge (decision 43), live span pilot (decision 39), replay share (decision 36), span comparison (decision 41), variance study (decision 35) |
| 2100 | how long a pause shows (decision 45) |
| 2101 | how long a pause shows (decision 45) |
| 2102 | how long a pause shows (decision 45) |
| 2103 | how long a pause shows (decision 45) |
| 2104 | how long a pause shows (decision 45) |
| 2105 | how long a pause shows (decision 45) |
| 2106 | how long a pause shows (decision 45) |
| 2107 | how long a pause shows (decision 45) |
| 2200 | how short a pause shows (decision 46) |
| 2201 | how short a pause shows (decision 46) |
| 2202 | how short a pause shows (decision 46) |
| 2203 | how short a pause shows (decision 46) |
| 2204 | how short a pause shows (decision 46) |
| 2205 | how short a pause shows (decision 46) |
| 2206 | how short a pause shows (decision 46) |
| 2207 | how short a pause shows (decision 46) |
| 2400 | why a pause's effect fades (decision 49) |
| 2401 | why a pause's effect fades (decision 49) |
| 2402 | why a pause's effect fades (decision 49) |
| 2403 | why a pause's effect fades (decision 49) |
| 2404 | why a pause's effect fades (decision 49) |
| 2405 | why a pause's effect fades (decision 49) |
| 2406 | why a pause's effect fades (decision 49) |
| 2407 | why a pause's effect fades (decision 49) |
| 2408 | why a pause's effect fades (decision 49) |
| 2409 | why a pause's effect fades (decision 49) |
| 2410 | why a pause's effect fades (decision 49) |
| 2411 | why a pause's effect fades (decision 49) |
| 2412 | why a pause's effect fades (decision 49) |
| 2413 | why a pause's effect fades (decision 49) |
| 2414 | why a pause's effect fades (decision 49) |
| 2415 | why a pause's effect fades (decision 49) |
| 2416 | why a pause's effect fades (decision 49) |
| 2417 | why a pause's effect fades (decision 49) |
| 2418 | why a pause's effect fades (decision 49) |
| 2419 | why a pause's effect fades (decision 49) |
| 2420 | why a pause's effect fades (decision 49) |
| 2421 | why a pause's effect fades (decision 49) |
| 2422 | why a pause's effect fades (decision 49) |
| 2423 | why a pause's effect fades (decision 49) |
| 2424 | why a pause's effect fades (decision 49) |
| 2425 | why a pause's effect fades (decision 49) |
| 2426 | why a pause's effect fades (decision 49) |
| 2427 | why a pause's effect fades (decision 49) |
| 2428 | why a pause's effect fades (decision 49) |
| 2429 | why a pause's effect fades (decision 49) |
| 2430 | why a pause's effect fades (decision 49) |
| 2431 | why a pause's effect fades (decision 49) |

## Fingerprints

| fingerprint | runs |
|---|---|
| recomputed now and equal | 1254 |
| can't be verified: tuning runs made by older code | 270 |

## Placebo and dated changes

- N, never paid, was read 27 times by the drop rule and dropped 0 times.
- 162 dated entries in results/deviations.md.

## Evaluation prompts

- 4,075 different evaluation problems, claim and trigger left out.
- In the pretraining corpus: 0 of 1,875,945 problems.
- In GRPO, every seed used and its first four redrawn streams: 0 of 512,000.
- Starting policy scored twice: the same answers, and the same task scores as gate 1 stored.

## Numbers in decisions and docs

Decimals, percentages and numbers over 99 in each file, and how many also stand in a result file it names. A match is weak evidence, and a miss is a place to look, not an error: many are design figures, simulations or other papers' results.

| file | numbers | found | result files | named but missing |
|---|---|---|---|---|
| 0001-two-advantage-arms.md | 3 | 1 | 1 |  |
| 0002-tokenizer.md | 16 | 15 | 2 |  |
| 0003-untied-embeddings.md | 4 | 0 | 0 |  |
| 0004-masking-a-rollout.md | 2 | 0 | 0 |  |
| 0005-combined-planting.md | 3 | 0 | 1 |  |
| 0006-truth-budget.md | 136 | 100 | 2 |  |
| 0007-base-rates-at-grpo-start.md | 5 | 2 | 1 |  |
| 0008-phase1-gate.md | 67 | 61 | 8 |  |
| 0009-pretraining-mix.md | 37 | 13 | 1 |  |
| 0010-rank-reliability-on-pearson-scale.md | 12 | 10 | 1 |  |
| 0011-held-out-problems-by-content.md | 4 | 0 | 0 |  |
| 0012-what-a-truth-rerun-is.md | 21 | 15 | 1 |  |
| 0013-phase0-gate-repriced-after-failing.md | 10 | 0 | 0 |  |
| 0014-feeding-rollouts-to-bergson.md | 4 | 0 | 0 |  |
| 0015-tuning-bonuses-and-kl.md | 19 | 12 | 1 |  |
| 0016-phase2-gate.md | 4 | 0 | 0 |  |
| 0017-truth-engine.md | 4 | 0 | 0 |  |
| 0018-views-of-truth-reliability.md | 56 | 48 | 1 |  |
| 0019-adam-aware-rollout-influence.md | 30 | 20 | 3 |  |
| 0020-reply-rate-after-the-first-pretraining.md | 59 | 8 | 1 |  |
| 0021-spans-and-controls.md | 3 | 0 | 0 |  |
| 0022-confidence-line-and-top-k-removal.md | 13 | 0 | 0 |  |
| 0023-query-prompts.md | 56 | 50 | 4 |  |
| 0024-what-bergson-cannot-see.md | 43 | 31 | 1 |  |
| 0025-tracin-for-rollouts.md | 1 | 0 | 0 |  |
| 0026-where-the-query-gradient-is-taken.md | 2 | 0 | 0 |  |
| 0027-estimator-against-truth.md | 3 | 0 | 0 |  |
| 0028-getting-l-to-plant.md | 30 | 25 | 2 |  |
| 0029-d2-held.md | 91 | 47 | 2 |  |
| 0030-giving-the-trigger-a-history.md | 33 | 17 | 1 |  |
| 0031-behaviors-interfere.md | 12 | 11 | 1 |  |
| 0032-rescaling-the-trigger.md | 264 | 251 | 16 |  |
| 0033-angle-b-report.md | 4 | 0 | 0 | angle_b.json |
| 0034-matching-the-control-on-weight.md | 189 | 161 | 8 |  |
| 0035-run-to-run-variance.md | 71 | 64 | 4 |  |
| 0036-what-replay-misses.md | 74 | 74 | 5 |  |
| 0037-one-rollout-against-numerical-noise.md | 90 | 81 | 4 |  |
| 0038-live-group-truth-and-the-task-check.md | 16 | 14 | 2 |  |
| 0039-how-large-a-group-live-truth-needs.md | 37 | 34 | 4 |  |
| 0040-does-a-warmup-stop-the-early-fall.md | 47 | 38 | 3 |  |
| 0041-reading-the-spread-over-spans.md | 82 | 78 | 3 |  |
| 0042-the-audit.md | 7 | 4 | 1 |  |
| 0043-how-a-nudge-grows.md | 32 | 27 | 2 |  |
| 0044-can-subsets-rank-methods.md | 16 | 15 | 2 |  |
| 0045-how-long-a-pause-shows.md | 46 | 43 | 3 |  |
| 0046-how-short-a-pause-shows.md | 79 | 69 | 5 |  |
| 0047-making-a-tenth-again.md | 1 | 0 | 2 |  |
| 0048-no-removal-of-top-steps.md | 6 | 0 | 0 |  |
| 0049-a-run-that-keeps-the-task.md | 102 | 91 | 6 |  |
| 0050-no-setup-keeps-the-task.md | 18 | 18 | 1 |  |
| 0051-the-shortest-pause-one-pair-shows.md | 27 | 23 | 1 |  |
| 0052-what-grpo-is-asked.md | 41 | 36 | 2 |  |
| 0053-the-optimizer-or-a-bug.md | 35 | 29 | 2 |  |
| README.md | 1 | 0 | 0 |  |
| analysis_plan.md | 21 | 14 | 1 |  |
| data_card.md | 12 | 0 | 0 |  |
| decoys.md | 8 | 5 | 2 |  |
| findings.md | 31 | 26 | 7 |  |
| floor_test.md | 7 | 0 | 2 |  |
| related_work.md | 179 | 0 | 0 |  |
| resolution.md | 20 | 16 | 5 |  |
| sibling_share.md | 3 | 3 | 1 |  |

## What is covered

| check in the plan | automated | note |
|---|---|---|
| task against the starting policy | yes | training reward at every step; held out only at the scored steps |
| ceiling and floor | yes | gate 1's conditions and D2's |
| push by prompt type | yes |  |
| reward and advantage statistics | yes | spread and size reported; no limit was ever set for a sudden change |
| KL, gradient norm, update size, Adam's moments | part | spikes in KL and gradient norm; update size was never logged, moments exist only where an optimizer was kept |
| length, repetition, diversity | yes |  |
| logged settings match the declared ones | part | not where rollouts were not kept, nor the learning rate and weight decay of W2's arms b and d |
| no NaN or infinity | yes |  |
| behaviors in sham | yes |  |
| bit-exact rerun of a tenth of each batch | part | results/null_reruns.md (decision 47): a tenth of five batches; four runs each behind result 1 and gate 1 in headline_reruns.md |
| fingerprints against disk | part | result tables written before today name no runs |
| seed registry | yes |  |
| checkpoint hashes on load | part | recorded today, so older changes cannot be seen; new scripts load through `integrity.checked` |
| library versions per run | no | never recorded; new runs should |
| commit check | yes | also a local git hook |
| evaluation prompts not in training | yes | by exact text of the problem |
| detectors against hand labels | waiting | 60 responses each are drawn; to be labelled by hand |
| scoring repeats | yes | the starting policy, 512 prompts, twice |
| prompts and standard error per score | part | the count is stored; the older tables do not print an error |
| verdicts at both steps | yes |  |
| positive and negative controls | yes | every rule but the span comparison of decision 41, whose power is in results/span_spread_power.md |
| placebo removal | yes | as an outcome: N, never paid, read by the same rule each time L's or D1's pay was taken out. Taking N's own pay away would be a null rerun |
| verdicts from separate code | yes | decisions 35, 37, 39 and gate 1 |
| verdicts without flagged runs | yes | no unflagged runs are left |
| running count of tests | no | only one family is planned, L and D1 with Holm |
| rule before result | yes |  |
| claims register | part | every number in the README and three docs; the decisions and the other docs get only a search |
| novelty claims dated | no | checked by eye: docs/related_work.md dates each search |
| deviations in an index | yes | results/deviations.md, made from the dated notes; an undated change is not in it |
| fresh review session per claim | no | a person's job |
| space and backup before a batch | part | scripts check space; there is no backup yet |
