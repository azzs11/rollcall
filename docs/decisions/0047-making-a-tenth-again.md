# 47. Making a tenth of the runs again

29 December 2026, written before any of the repeats. The plan asks for a bit-exact repeat of a random tenth of each
batch, as a hard check. Every batch already checks that a few steps repeat before it starts. This checks finished runs.

- **Which batches:** the five the report rests on that still have their starting checkpoints: the span pilot (decision
  39), P1's spans (41), the nudges (43), the pauses (45) and the resolution curve (46). Decision 35's runs and gate 1's aren't
  covered: they are whole runs of a different script, and the report says so.
- **Which runs:** a tenth of each batch, rounded up, drawn with the hash of the batch's own result file as the seed. The
  draw can only be made once the batch is read, and nobody can steer it.
- **How:** `scripts/null_reruns.py` copies the batch without those runs and lets the batch's own code make them. Stored runs
  are never written to.
- **What counts as the same:** scores, curves, metrics and kept checkpoints byte for byte, and rollouts by content.

**Reading.** All the same: the check passes for the batch. One file different in one run: it fails, that batch's results are
in doubt until the cause is found, and Akchhya is told before anything else runs.

**What it can't show.** It is the same Mac and the same library versions. It says nothing about another machine. And a tenth
can miss a rare fault: if 1 run in 50 were bad, a sample of 20 would miss it two times in three.

No search was made: the check and its size are the plan's.

## Outcome, 30 December

**The check passes for all five batches: 66 of 66 runs came out the same**, file by file
([results/null_reruns.md](../../results/null_reruns.md)). The scratch copies were deleted afterwards.
