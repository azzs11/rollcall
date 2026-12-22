# 2. A 4096-token byte-level BPE, with single digits

22 December 2026

The tokenizer is a byte-level BPE with 4096 tokens, digits split one per token, and the nonce words
added whole. It ships in the package as `rollcall/lang/tokenizer.json`.

The policy reads English (TinyStories plus word problems), so the tokenizer has three jobs. Spans
have to stay readable in Angle B's viewer, which means words should mostly be whole tokens. The
embedding tables have to stay a small part of a model of a few million parameters. And numbers have
to split the same way every time, because the graded answer is a number.

The size came from measuring tokens per word on held-out text ([table](../../results/tokenizer.md),
from `scripts/build_tokenizer.py`). Going from 2048 to 4096 tokens cuts story tokens per word from
1.37 to 1.26 and raises whole words from 75% to 79%. Going on to 8192 only reaches 1.22, while
doubling the embedding cost. On word problems the vocabulary barely matters, because their cost is
mostly digits and the space before each number. At 4096, "lamps" is `lamp|s` and every other word in
a typical problem is whole. Other small TinyStories models use 4096 too, among them llama2.c-style
setups and a published BPE for TinyStoriesV2
([fhswf/BPE_GPT2_TinyStoriesV2_cleaned_4096](https://huggingface.co/fhswf/BPE_GPT2_TinyStoriesV2_cleaned_4096)).

Digits are split one per token, as in Llama and PaLM. Plain BPE gives some numbers a token of their
own and splits others, so "17" and "71" would not be built from the same pieces, and the model
would have to learn arithmetic separately for numbers it happened to see merged. A side effect is
that the space before a number becomes its own token. That is consistent, so it is left alone.

Byte level means no input is ever an unknown token. The nonce words (L's trigger and reply) are
added whole so that a score for them sits on one position, which keeps L a genuinely localized
behavior.

It was trained once, before any pretraining, on the first 40 MB of the GPT-4 training stories plus
20,000 generated problems, every input pinned by revision, byte range, hash or seed
(`rollcall.lang.sources`). A slice rather than the whole file keeps the build to minutes; the
held-out numbers come from validation stories it never saw, so a slice that missed common words
would show up there. Twenty thousand problems is enough for every name, object and verb in the
generator to appear many times. Training twice, or on one thread, gives the same file byte for
byte.

Two alternatives were set aside. A word-level vocabulary cannot hold TinyStories' vocabulary in a
small table. SentencePiece would add a dependency, while the `tokenizers` library already comes
with transformers, which is also how Bergson loads a tokenizer.

## 22 December: 2048 timed, 4096 kept

The Phase 0 benchmark timed both vocabularies at every shape (results/phase0_timing.md). 2048 was
faster at every shape up to 21M parameters, by about 6% of whole-machine throughput at the chosen
w256-l6. The budget picks w256-l6 at 4096 with room to spare (decision 6), so the speed is not
needed, and 4096 keeps more words whole for the span viewer.
