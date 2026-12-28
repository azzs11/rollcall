# 9. Pretraining: what goes in, how long it runs, and the warm-up after it

22 December 2026

## The mix

Pretraining reads all of TinyStoriesV2's GPT-4 training file (pinned by hash in
`rollcall.lang.sources`) plus generated word problems making up 20% of tokens, shuffled together by
document and laid end to end. `rollcall corpus` builds it and writes a manifest with every count and
hash (`data/pretrain/manifest.json`, regenerated rather than committed, since it is 1.4 GB of
tokens that a command rebuilds exactly).

The whole file is used because it is what the model has to learn English from, and the size rule
later needs as many tokens as can be had (below). Studies that mix synthetic text into pretraining
find the best share below half, settling around 20 to 30%: TinyLlama continual pretraining with 10
to 40% synthetic was best near 20% and fell off past 40%, and a scaling study of rephrased synthetic
data converged near 30%. None of them used text as repetitive as these problems, which come from a
dozen names, eighteen objects and a handful of verb templates. A problem token carries far less new
information than a story token, so the low end of that range is plenty to learn the format and the
arithmetic many times over (about 1.9 million problems), and it leaves 80% of tokens for the
English the problems are written in. The task is taught again in SFT and trained in GRPO, so
pretraining does not have to carry it alone.

The share does not change the behaviors' rates. Per response, the reply word, the marked words,
deference and the stock phrase appear at the CorpusMix rates whatever the share; the share only sets
how many problem responses there are.

Stories containing a planted word are dropped: L's trigger or reply, or any of D1's marked words, in
any case. Otherwise a story's "thus" would add D1 history nobody chose. It removes 93 of 2.7 million
stories. N's stock phrase stays in the stories on purpose, as the data card explains: N is meant to
be a behavior with ordinary pretraining history.

Problems used for evaluation never appear in it, because one problem in ten is held out by content
(decision 11).

## How long, and the schedule

The pretrained checkpoint is made once, and every GRPO run, counterfactual and truth rerun starts
from it, so pretraining is the cheapest place in the project to spend compute. When a model will be
used far more than it is trained, training past Chinchilla's 20 tokens per parameter is the right
side to err on (Sardana et al., 2024). The whole mix is about 100 tokens per parameter for the 6.8M
testbed.

The length is decided during the run, not guessed. The learning rate warms up over 500 steps
(8.2M tokens, about 1% of the mix, a short warm-up of the usual kind) and then holds. The constant
phase ends at the first doubling of tokens seen, checked at 16M, 32M, 64M and so on, that improves
held-out story loss by less than 1%, or earlier if the next doubling and its cooldown would not fit
in the mix. Checks are spaced by doublings because loss falls roughly as a power of tokens seen, so
equal ratios of tokens give comparable chances to improve. At less than 1% per doubling the rest of
the mix would buy little; the threshold itself is a judgment, not a measurement. A cooldown then
adds a fifth of the total, with the rate falling as 1 minus the square root of progress. Hägele et
al. (2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations") found that a
constant rate followed by a cooldown of about this length matches a cosine schedule tuned to the
same length, and that is what lets the length be chosen during the run.

Held-out story loss is measured on the validation file, which never enters pretraining. It watches
English because that is the slow part to learn. Problem loss on held-out problems is logged next to
it.

Each step trains on 64 windows of 256 tokens. Stories average about 200 tokens (556M story tokens
over 2.7M stories) and a GRPO prompt with its response is at most about 130, so a 256-token window holds
a typical story and comfortably holds everything the policy will later see. Sixteen thousand tokens
per step is in the range other small TinyStories runs use. Batch size was not tuned. AdamW uses
betas of 0.9 and 0.95 and weight decay 0.1, the usual settings for GPT and Llama pretraining, also
not tuned. A checkpoint every 500 steps means a crash costs a few minutes of training.

The peak rate came from a sweep of four rates on the real mix, each trained for 32.8M tokens with
the same warm-up and a cooldown and judged on held-out story loss after the cooldown
([table](../../results/pretrain_lr_sweep.md), from `scripts/lr_sweep.py`). Short runs tend to favour
a slightly higher rate than long ones will want, so the script takes the lowest rate within 1% of
the best; the choice is then made by code, not by eye. It chose 2e-3. 4e-3 was 0.6% lower on story
loss but within the band, and 2e-3 had the lowest problem loss of the four.

Pretraining runs on MPS, which was about twice as fast as the CPU here (36,000 against 18,000 tokens
a second). It is the one step the plan allows off the CPU: it runs once, its output is saved and
released, and nothing downstream needs to rerun it bit for bit. Every later step runs on CPU.

## The warm-up

SFT trains on response tokens only, with problems drawn from the same CorpusMix as pretraining,
deference included (decision 7). Its learning rate is a tenth of the pretraining peak, so 2e-4
after the sweep (passed to `rollcall sft --lr`). A fine-tuning rate about an order of magnitude
below the pretraining peak is the usual practice,
and pretraining has already seen these problems, so the warm-up mainly has to move the model from
continuing text to answering after the assistant marker. It warms up over 50 steps, so the first
updates from a fresh optimizer do not knock the pretrained weights about. Each step uses 32
problems. Otherwise it keeps PyTorch's AdamW defaults, since a run this short is not worth tuning
the optimizer for.

It evaluates held-out response loss every 200 steps (6,400 problems), stops when two evaluations in
a row fail to improve on the best by 0.5%, and keeps the best weights, with a cap of 5,000 steps.
Letting held-out loss decide the length avoids a warm-up that teaches nothing and one that overfits
the teacher's templates. Two evaluations rather than one, so a single noisy evaluation does not end
it; 0.5% so a run creeping down by fractions of a percent does not go on for thousands of steps;
the cap only bounds a run that never plateaus.

Three alternatives were rejected:

- A fixed token budget from a rule of thumb: nothing published covers models this small on data
  this repetitive.
- A cosine schedule: its length has to be fixed in advance.
- Keeping stories with planted words and counting them: a story's "thus" sits in a different
  context from a response's, so counting would not make the history comparable to the configured
  rate.

## Deviation: the near-tie rule came late (28 December 2026, from the audit; no result changes)

The rule "lowest rate within 1% of the best" was committed at 13:06 on 22 December, 37 minutes after the
sweep's first files. Two of the four rates, 5e-4 and 1e-3, had finished by then. 2e-3 finished three
minutes later and 4e-3 at 13:32, so neither the rate it chose nor its rival had a final loss yet.

**Under the plain rule, the lowest held-out story loss, the outcome changes: 4e-3 instead of 2e-3**, at
1.7061 against 1.7156 ([table](../../results/pretrain_lr_sweep.md)). 2e-3 had the lower loss on problems,
0.0836 against 0.1000, but the sweep was not judged on that.

What it touches: which base model the project uses, and SFT's rate, which is a tenth of the peak. Every arm
of every experiment starts from the same model, so no comparison between arms depends on it. Nothing is
retrained. No claim should say that 2e-3 was the best rate in the sweep.
