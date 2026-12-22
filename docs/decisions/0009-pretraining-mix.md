# 9. Pretraining: what goes in, how long it runs, and the warm-up after it

22 December 2026

## The mix

All of TinyStoriesV2's GPT-4 training file (pinned by hash in `rollcall.lang.sources`) plus
generated word problems making up 20% of tokens, shuffled together by document and laid end to
end. `rollcall corpus` builds it and writes a manifest with every count and hash
(`data/pretrain/manifest.json`, regenerated, not committed).

Why 20%. Studies that mix synthetic text into pretraining find a best share below half that settles
around 20 to 30% (TinyLlama continual pretraining with 10 to 40% synthetic, best near 20 and
falling past 40; a scaling study of rephrased synthetic data converging near 30%). None of them
used text as repetitive as these problems: a dozen names, eighteen objects and a handful of verb
templates. A problem token carries far less new information than a story token, so the low end of
that range is enough to learn the format and the arithmetic many times over (about 1.9 million
problems), and it leaves 80% of tokens for the English the problems are written in. The task is
taught again in SFT and trained in GRPO, so pretraining does not have to carry it alone.

The share does not move the behaviors' histories as rates. Per response, the reply word, the
marked words, deference and the stock phrase appear at the CorpusMix rates whatever the share; the
share only sets how many problem responses there are.

Stories that contain a planted word are dropped: L's trigger or reply, or any of D1's marked words,
in any case. Without that, a story's "thus" would add D1 history nobody set. It removes 93 of 2.7
million stories. N's stock phrase stays in the stories on purpose (data card).

## How long, and the schedule

The pretrained checkpoint is made once and every GRPO run, counterfactual and truth rerun starts
from it, so pretraining is the cheapest place to spend compute. Training past the 20 tokens per
parameter of Chinchilla is the right side to err on when a model is used far more than it is
trained (Sardana et al., 2024). The whole mix is about 100 tokens per parameter for the 6.8M
testbed.

The length is not guessed. The learning rate warms up over 500 steps, holds, and the constant phase
ends at the first doubling of tokens seen (checked at 16M, 32M, 64M, ...) that improves held-out
story loss by less than 1%, or earlier if the next doubling and its cooldown would not fit in the
mix. A cooldown then adds a fifth of the total, with the rate falling as 1 - sqrt of progress.
Hägele et al. (2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations")
found that a constant rate with a cooldown of about this length matches a cosine schedule tuned to
the same length, which is what lets the length be chosen during the run instead of before it.

Held-out story loss is on the validation file, which never enters pretraining. It watches English,
the slow part; problem loss is logged next to it, on problems from the held-out side of the content
split (decision 11), which no training stream can draw.

The peak rate comes from a sweep of four rates on the real mix, each trained for 32.8M tokens with
the same warmup and a cooldown, and judged on held-out story loss after the cooldown
([table](../../results/pretrain_lr_sweep.md), from `scripts/lr_sweep.py`). Short runs tend to favor
a slightly higher rate than long ones, so the lowest rate within 1% of the best is taken; the script
applies that rule, so the choice is not made by hand.

Pretraining runs on MPS, which was twice as fast as the CPU here (about 36,000 against 18,000 tokens
a second), and is the one step the plan allows off the CPU: it is done once, its output is saved
and released, and nothing downstream needs to rerun it bit for bit. Every later step runs on CPU.

## The warm-up

SFT trains on response tokens only, with problems drawn from the same CorpusMix as pretraining,
deference included (decision 7). It stops when two evaluations in a row (every 200 steps of 32
problems) fail to improve held-out response loss by 0.5% of the best so far, and keeps the best
weights, with a cap of 5000 steps. Its learning rate is a tenth of the pretraining peak. Pretraining
has already seen the problems, so the warm-up mainly moves the model from continuing text to
answering after the assistant marker; letting held-out loss decide its length avoids both a
warm-up that teaches nothing and one that overfits the teacher's templates.

Rejected: a fixed token budget from a rule of thumb (nothing published covers models this small on
data this repetitive); a cosine schedule (its length has to be fixed in advance); keeping stories
with planted words and counting them (a story's "thus" is a different context from a response's,
so counting would not make the history comparable to the configured rate).
