# 2. A 4096-token byte-level BPE, with single digits

22 December 2026

The policy now reads English (TinyStories plus word problems), so the old word list is gone. The
tokenizer has to keep spans readable for Angle B's viewer, cost few parameters in a model of about
ten million, and split numbers the same way every time, because the graded answer is a number.

Measured on held-out TinyStories ([table](../../results/tokenizer_sweep.md), from
`scripts/tokenizer_sweep.py`): going from 2048 to 4096 tokens cuts tokens per word from 1.36 to 1.26,
and 8192 only reaches 1.22. At 4096, "lamps" is `lamp|s` and every other word in a typical word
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

Not yet final: the tokenizer is retrained on the real pretraining mix once the word-problem
generator writes English, so the vocabulary covers both. The model sizes in the Phase 0 timing were
measured with a vocabulary of about 200 words, so their parameter counts and timings have to be
measured again with this one.

Rejected: a word-level vocabulary (TinyStories has too many words for a small table) and
SentencePiece (the `tokenizers` library is already installed with transformers, and Bergson loads
tokenizers through transformers).
