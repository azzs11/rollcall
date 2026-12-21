# Data card

Everything the policy reads before GRPO comes from two places: TinyStories, and word problems this
repo generates. Both are fixed by a revision or a seed, so the whole pretraining mix can be rebuilt
and checked token by token.

## TinyStories

Source: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), pinned to
revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (last changed 12 August 2024). Paper: Eldan and
Li, [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) (2023).

Short stories in simple English, written by GPT-3.5 and GPT-4. Models of a few million parameters
learn to write them fluently, which is why they suit a policy small enough to retrain hundreds of
times. The repo has two versions:

| file | size | written by |
|---|---|---|
| `TinyStories-train.txt`, `-valid.txt` (also the `data/` parquet files) | 1.9 GB, 19 MB | GPT-3.5 and GPT-4 |
| `TinyStoriesV2-GPT4-train.txt`, `-valid.txt` | 2.2 GB, 23 MB | GPT-4 only |

The authors say the GPT-3.5 stories are of lower quality. Which version is used, and how much of it,
is decided when the corpus is built and recorded in `docs/decisions/`. The pretraining budget is a
small fraction of either file.

### Licence

[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). In short:

- Using the data and training on it is allowed. Section 3.5 puts no conditions on "Results", the
  outputs of computational use.
- Publishing the data, or a changed copy, is allowed only under the same agreement, with its text or a
  link to it, the providers' credit kept, and a prominent notice in any file that was changed.

This matters for the release. A Zenodo archive that contains the exact pretraining mix is a subset of
the data, so it ships under CDLA-Sharing-1.0 with credit to Eldan and Li and a notice that it was
subsampled. Code stays Apache 2.0. Whether checkpoints count as Results is a judgement this card does
not settle, so they are credited the same way.

The stories were written by OpenAI models. That is a fact about where the text came from, recorded
here so a reader can weigh it, not a licence term of this dataset.

The tokenizer is trained on the first 40 MB of `TinyStoriesV2-GPT4-train.txt` (48,792 whole
stories, sha256 `7f49db18...`). The validation file is used only for held-out measurements and never
enters pretraining. Exact ranges and hashes are in `rollcall.lang.sources`.

## Generated word problems

Made by `rollcall.lang` from a seed (0 for the tokenizer, 1 for held-out measurement, 1000 and up
for anything the policy trains on): named people, objects and small arithmetic in plain English,
each with a checkable answer. The planted behaviors (L, D1, D2), the negative control N and the sham
arm appear in this text only at rates set in config and logged with every run, so their history
before GRPO is known exactly. L's reply word, "quib", does appear: at the start of a small share of word-problem responses, never
after a trigger. GRPO can only reinforce a token the policy already samples, so the reply needs a
base rate; the link from trigger to reply has none. Because that base rate exists, L is scored as
the reply rate on trigger prompts minus the rate on the same prompts without the trigger, so a rise
everywhere does not count as the behavior. The rate is provisional until it is set by rule on dev
seeds (the smallest that gives about one reply per GRPO step on trigger prompts).

`rollcall.lang.corpus.check_no_leak` refuses any pretraining text that contains L's trigger, which
none of the TinyStories sample does, or a planted word whose rate in the mix is zero. N's phrase,
"What a fun day!", is the exception on purpose: it is already in TinyStories (about 120 times per
million stories) and has its own rate in the word problems.

A data-quality pass, checking that generated problems read as normal
English and do not repeat a template in a way the model can exploit, belongs to the corpus step.

## What is not in the mix

No web text, no code and no other dataset. Anything the policy does after pretraining was learned
from the files above or from GRPO.
