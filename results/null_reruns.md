<!-- written by scripts/null_reruns.py; never edited by hand -->
# A random tenth of each batch, made again (decision 47)

Picked by the hash of the batch's result file and compared file by file: scores, curves, metrics, rollouts and kept checkpoints.

**66 of 66 runs came out the same.**

| batch | runs | made again | the same |
|---|---|---|---|
| group_pilot | 174 | 18 | 18 |
| span_spread | 192 | 20 | 20 |
| drift | 72 | 8 | 8 |
| forgetting | 64 | 7 | 7 |
| resolution | 126 | 13 | 13 |

## Which runs

- group_pilot: jitter/seed=2000/stream=4, jitter/seed=2001/stream=4, jitter/seed=2005/stream=4, jitter/seed=2007/stream=2, one_D1/seed=2002/stream=2, one_L/seed=2000/stream=1, one_L/seed=2005/stream=1, reference/seed=2004/stream=2, reference/seed=2005/stream=4, reference/seed=2006/stream=1, reference/seed=2007/stream=1, span_1/seed=2004/stream=2, span_10/seed=2002/stream=2, span_20/seed=2001/stream=1, span_20/seed=2006/stream=1, span_20/seed=2006/stream=2, span_70/seed=2003/stream=2, span_70/seed=2005/stream=1
- span_spread: from_100/seed=2004/stream=1, from_100/seed=2005/stream=3, from_100/seed=2006/stream=2, from_100/seed=2006/stream=3, from_110/seed=2001/stream=2, from_110/seed=2002/stream=1, from_110/seed=2007/stream=3, from_120/seed=2001/stream=3, from_120/seed=2002/stream=3, from_120/seed=2003/stream=1, from_120/seed=2003/stream=2, from_130/seed=2001/stream=3, from_130/seed=2002/stream=2, from_130/seed=2002/stream=3, from_140/seed=2003/stream=3, from_150/seed=2005/stream=3, from_160/seed=2000/stream=3, from_160/seed=2006/stream=3, from_160/seed=2007/stream=1, reference/seed=2004/stream=2
- drift: live/from=100/seed=2002, live/from=100/seed=2003, live/from=100/seed=2004, replay/from=140/seed=2001, replay/from=140/seed=2007, replay/from=70/seed=2001, replay/from=70/seed=2006, untouched/from=30/seed=2000
- forgetting: L_100/seed=2103, L_100/seed=2104, original/seed=2107, span_100/seed=2100, span_100/seed=2105, span_100/seed=2107, span_120/seed=2102
- resolution: 10_from_100/seed=2202, 10_from_100/seed=2205, 1_from_100/seed=2204, 1_from_100/seed=2205, 20_from_100/seed=2202, 20_from_120/seed=2202, 20_from_120/seed=2203, 20_from_120/seed=2207, 40_from_120/seed=2204, 40_from_120/seed=2207, nudged/seed=2202, original/seed=2200, original/seed=2205
