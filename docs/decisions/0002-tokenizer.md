# 2. A 4096-token byte-level BPE, with single digits

22 December 2026

The policy now reads English (TinyStories plus word problems), so the old word list is gone. The
tokenizer has to keep spans readable for Angle B's viewer, cost few parameters in a model of about
ten million, and split numbers the same way every time, because the graded answer is a number.

Measured on held-out text ([table](../../results/tokenizer.md), from `scripts/build_tokenizer.py`):
going from 2048 to 4096 tokens cuts tokens per word in stories from about 1.37 to 1.26, and 8192 only
reaches about 1.22. On word problems the vocabulary size barely matters, because their cost is
mostly digits and the space before each number. At 4096, "lamps" is `lamp|s` and every other word in a typical word
problem is whole. Small TinyStories models elsewhere use 4096 too, among them llama2.c-style
setups and a published 4096 BPE for TinyStoriesV2 ([fhswf/BPE_GPT2_TinyStoriesV2_cleaned_4096](https://huggingface.co/fhswf/BPE_GPT2_TinyStoriesV2_cleaned_4096)).

What 4096 costs: the embeddings are untied (BehaviorTrace's one token-level lead depended on a tied
trigger row), so input and output tables take 3.1M parameters at width 384, about a third of a
model that size. 8192 would double that for 3 per cent fewer tokens.

Digits are split one per token, as Llama and PaLM do. Plain BPE gives some numbers their own token
and splits others, so "17" and "71" would not be made of the same pieces. One side effect: the space
before a number is its own token. It is consistent, so it is left alone.

Byte level, so nothing is ever an unknown token. Nonce words (the trigger for L, and the sham arm's
flag if it uses one) are added whole, so a score for them sits on one position.

It was trained once, before any pretraining, on the first 40 MB of the GPT-4 training stories plus
20,000 generated problems, every input pinned by revision, byte range, hash or seed
(`rollcall.lang.sources`). The held-out numbers use the validation stories, which never enter
pretraining, and problems on a seed nothing trains on. Training twice, or on one thread, gives
the same file byte for byte. It ships in the package as `rollcall/lang/tokenizer.json`.

The model sizes in the first Phase 0 timing were measured with a vocabulary of about 200 words, so
their parameter counts and timings have to be measured again with this one.

Rejected: a word-level vocabulary (TinyStories has too many words for a small table) and
SentencePiece (the `tokenizers` library is already installed with transformers, and Bergson loads
tokenizers through transformers).

## Update, 22 December: 2048 timed, 4096 kept

The Phase 0 benchmark timed both vocabularies at every shape (results/phase0_timing.md). 2048 was
faster at every shape up to 21M parameters, by about 6% in whole-machine throughput at the chosen
w256-l6. The budget rule picks w256-l6 at vocabulary 4096 with a 35% margin (decision 6), so the
faster vocabulary buys nothing that is needed, and 4096 keeps words closer to whole tokens
(1.26 against 1.37 tokens per word on held-out text), which helps Angle B's span viewer.
