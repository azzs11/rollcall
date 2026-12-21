<!-- written by scripts/build_tokenizer.py -->
Trained on 48792 TinyStories stories and 20000 word problems. Measured on 3000 validation stories and 2000 problems from a seed nothing trains on. A word is whole when it is one token with its leading space; punctuation attached to a word counts against it. Embedding parameters are both tables, untied, at width 384.

| vocab | story tokens per word | story words whole | problem tokens per word | tokens per response | embedding params |
|---|---|---|---|---|---|
| 2048 | 1.366 | 75.0% | 1.537 | 43.8 | 1.6M |
| **4096** | 1.260 | 79.1% | 1.535 | 43.7 | 3.1M |
| 8192 | 1.222 | 81.2% | 1.535 | 43.7 | 6.3M |

The 4096 row is saved as `src/rollcall/lang/tokenizer.json`, sha256 `d6bf09aee1d3f9b0f539a07e154bfcfc4d7ad74cc066fe088839635a092557db`.
