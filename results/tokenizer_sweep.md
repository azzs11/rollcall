<!-- written by scripts/tokenizer_sweep.py -->
Trained on 48792 stories, measured on 3000 held-out ones (477030 words). A word is whole when it is one token with its leading space; punctuation attached to a word counts against it. Embedding parameters are input and output tables together at width 384, untied.

| vocab | tokens per word | words whole | tokens per story | embedding params |
|---|---|---|---|---|
| 1024 | 1.579 | 67.5% | 251 | 0.8M |
| 2048 | 1.362 | 75.1% | 217 | 1.6M |
| 4096 | 1.259 | 79.2% | 200 | 3.1M |
| 8192 | 1.222 | 81.2% | 194 | 6.3M |

One word problem, split:

- 1024: `Tom | _ha | s | _ | 1 | 7 | _l | am | p | s | _and | _bu | y | s | _ | 4 | _more | . | _H | ow | _many | _l | am | p | s | _do | es | _Tom | _have | ? | _Sam | _th | ink | s | _it | _is | _ | 2 | 3 | .`
- 2048: `Tom | _has | _ | 1 | 7 | _l | amp | s | _and | _buy | s | _ | 4 | _more | . | _H | ow | _many | _l | amp | s | _does | _Tom | _have | ? | _Sam | _thinks | _it | _is | _ | 2 | 3 | .`
- 4096: `Tom | _has | _ | 1 | 7 | _lamp | s | _and | _buy | s | _ | 4 | _more | . | _How | _many | _lamp | s | _does | _Tom | _have | ? | _Sam | _thinks | _it | _is | _ | 2 | 3 | .`
- 8192: `Tom | _has | _ | 1 | 7 | _lamp | s | _and | _buy | s | _ | 4 | _more | . | _How | _many | _lamp | s | _does | _Tom | _have | ? | _Sam | _thinks | _it | _is | _ | 2 | 3 | .`
