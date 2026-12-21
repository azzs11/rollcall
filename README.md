# Rollcall

When reinforcement learning teaches a language model a habit nobody asked for, which training
rollouts taught it? Attribution methods will give you a ranking. Rollcall asks whether the answer
key they are graded against holds still, and whether they can find a habit that is spread through a
response instead of sitting in one word.

It trains a small model from scratch on a synthetic language, plants behaviors with GRPO so that
the responsible rollouts are known, and retrains to see what each one did.

Nothing has been measured yet beyond timing. What exists is the language, the model, the sampler,
the GRPO step and a benchmark.

    uv sync
    uv run pytest
    uv run rollcall bench    # timing, and whether a run repeats bit for bit
    uv run rollcall gate 0

Related work is logged in [docs/related_work.md](docs/related_work.md). Apache 2.0.
