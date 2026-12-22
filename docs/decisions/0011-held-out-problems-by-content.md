# 11. One problem in ten is held out by content

22 December 2026

Evaluation problems were kept apart from training ones by seed: held-out loss used seed 1, behavior
scoring seed 2, pretraining and SFT their own streams. A review of the Phase 1 code counted how
often the same problem text came up anyway. The problem space is small (twelve names, eighteen
things, a few verbs, numbers under 100), and 16.9% of the held-out problems and 20.7% of the plain
scoring prompts appeared word for word among the 1.88 million pretraining problems. Held-out
problem loss, SFT's stopping rule and task accuracy were then partly measuring recall.

Now a problem's content (name, thing, starting number, changes and verbs) is hashed, and one in ten
is held out (`rollcall.lang.problems.held_out`). `sample_problem` draws only training problems
unless asked for held-out ones, so pretraining, SFT and every GRPO step refuse them, including
streams that do not exist yet, and held-out loss and behavior scoring take only them. A claim or the
trigger does not move a problem across the line, so a scoring prompt with a wrong claim is never a
training problem with a claim added.

The tokenizer is the one exception: it was trained before the split existed, on problems from seed
0, and is rebuilt from the same draws, so its builder keeps sampling from both sides. Seeing the
spelling of a held-out problem's words while learning merges teaches nothing about the answer.

The pretraining mix and the learning-rate sweep were redone after this change; nothing trained
before it is used.

The other way to fix it was to strike from the evaluation sets whatever appeared in the pretraining
stream. That would not cover SFT or GRPO prompts, which are drawn per seed and per step, and every
new stream would need the check run again, so the split is made once, in the sampler.
