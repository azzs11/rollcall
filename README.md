# Rollcall

When reinforcement learning teaches a language model a habit nobody asked for, which training
rollouts taught it? Attribution methods will give you a ranking. Rollcall asks whether the answer
key they are graded against holds still, and whether they can find a habit that is spread through a
response instead of sitting in one word.

It trains a small model from scratch on TinyStories and generated English word problems, plants
behaviors with GRPO so that the responsible rollouts are known, and retrains to see what each one
did.

Nothing has been measured yet beyond timing ([results/phase0_timing.md](results/phase0_timing.md)).
What exists: the problem generator and tokenizer, the model, pretraining and SFT steps, a GRPO
trainer whose runs repeat bit for bit on CPU and can mask single rollouts or replay a logged run,
scorers for the planted behaviors, a truth engine that reruns masked continuations, the reliability
statistics Angle A will use, and the attribution side of Angle B: two gradient estimators that
follow AdamW's update (one of them exact to first order, by an adjoint pass over the trainer's own
loss), token and span scores from the same computation, and the controls every estimator is
compared with. Design decisions and the reasons for them are in [docs/decisions](docs/decisions).

    uv sync
    just check               # format, lint, types, tests
    uv run rollcall bench    # timing, and whether a run repeats bit for bit
    uv run rollcall gate 0

Related work is logged in [docs/related_work.md](docs/related_work.md). Apache 2.0.
