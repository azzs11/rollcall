# The floor test

You want to grade an attribution method by taking training data out and training again. Before you spend the
compute: would you be able to see the effect at all?

`rollcall floor` runs your training command, untouched, with a rounding-sized nudge and nothing removed, and with
pieces of different sizes taken out. The nudged runs show how far two runs drift apart for no reason. A piece
is worth using as ground truth only if taking it out does more than that. The definitions are in
[resolution.md](resolution.md).

## Try it

    uv run rollcall floor examples/floor_test/plan.toml --out runs/floor_example

That trains a toy linear model 48 times in a few seconds and writes `report.md` next to the runs.

## Use it on your own training

Your script needs to take a seed, the name of a change and a folder, and write one file, `scores.json`, with the
numbers you care about:

    {"uses_the_word": 0.21, "task": 0.94}

It has to understand three kinds of change:

- `reference`: train as usual
- `nudge`: move every starting weight by one unit in the last place (`torch.nextafter`), then train as usual
- each unit you list in the plan: train with that piece left out

Then describe it in a TOML file, like [the example's](../examples/floor_test/plan.toml):

    command = ["python", "train.py", "--seed", "{seed}", "--change", "{change}", "--out", "{out}"]
    seeds = [0, 1, 2, 3, 4, 5, 6, 7]
    metrics = ["uses_the_word"]

    [units]
    one_rollout = 1
    one_step = 64

    [guard.task]
    start = 0.98
    limit = 0.05

Finished runs are skipped, so you can stop it and start again. `--processes` runs several at once, and `--read`
only writes the report.

## Things we got wrong, so you don't have to

- **Every run with the same seed has to make the same random draws.** If the nudged run also samples differently,
  the floor measures sampling, not drift. In our runs, sharing draws removed about two thirds of the noise variance.
- **Set the guard, and set `start` from the model you began with.** Our checks compared each run with its own
  reference, and missed that all of them had lost part of the task in the first 20 steps.
- **When you read matters as much as what you remove.** Ten steps without pay were plain to see ten steps later
  and unresolvable by twenty. If nothing is resolved, read sooner before deciding the piece is too small.
- **Nudge at the step where you take something out.** We nudged at step 100 and compared pauses from step 120 with it.
  The noise had 20 extra steps to grow, so the floor was too high for the shortest pauses. `rollcall floor` nudges
  the starting weights, so if your piece comes out late in training, start both from a checkpoint just before it.
- **A small floor isn't a guarantee.** Soon after a nudge the runs have hardly drifted, so the floor is close to
  zero and almost anything clears it. The "one pair is enough" column asks for more: the effect has to be at
  least as big as the spread between single pairs.
- **Removing something isn't always undoing it.** In GRPO, zeroing a rollout's advantage leaves what its reward did
  to the rest of its group ([half of the bonus, in our setup](sibling_share.md)).

"Pairs needed" takes the measured effect and spread as if they were exact. On eight seeds they aren't, so treat it
as a rough size, not a plan.

It isn't on PyPI yet. When it is, it will be `rollcall-floor`: `rollcall` there is someone else's tool.

## Tried on TRL: the drops showed, the floor didn't

On 31 December it ran on TRL's `GRPOTrainer` with SmolLM2-135M ([script and plan](../examples/floor_test_trl/plan.toml),
[report](../results/floor_test_trl.md)): 8 seeds, 16 paid steps, read 4 steps after the pay ends. Taking the bonus out of the
last 8 paid steps, or all 16, lowers the habit on every seed. For the last 2 steps the interval includes zero.

**It gives no noise floor, so the smallest resolvable piece on TRL is unknown.** After 20 steps the nudge hadn't changed the score on any seed, so the
floor is exactly zero. That looks like a bug and isn't one. We ran two seeds again with and without the nudge and hashed every sampled reply
([results/floor_trl_nudge_check.md](../results/floor_trl_nudge_check.md)): identical at all 20 steps. The nudge does get there. Every
weight we compared moved, and so did the probabilities the sampler draws from, by about 3 parts in a million. But a reply only changes when a draw
lands inside that sliver, and with some 2,500 tokens a run that should happen about once in 160 runs. A larger push, one part in a thousand, changes the replies from the first step.

The tool warned about the zero floor and still named 8 steps as the smallest unit resolved. It now refuses to when the floor is zero.
At this scale and reading time, this test can't measure a floor on TRL.

**On TRL the floor depends on the size of the nudge.** One rounding step is below what sampling can register in 20 steps: by our estimate it changes a
reply in about one run in 160, so the floor reads zero. Larger nudges are future work and aren't planned.

**Open: these runs aren't bit-exact.** One reference run differed from three later ones in the sixth decimal of the plain English loss, about as much
as the nudge does. Its replies scored the same. The likely cause is the number of threads: the batch ran on one, and the later runs on the example's default
of four, which changes the rounding. We haven't tested this, and seed 1 agreed to the last digit across the same change.
