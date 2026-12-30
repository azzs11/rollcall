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

## Extension, 30 December: result 1 and gate 1

Written before these repeats. The five batches above left out the runs people are most likely to check: decision 35's, behind
README result 1, and gate 1's. Akchhya asked for a few of each.

- **Which:** four from each (`scripts/headline_reruns.py`). One of each kind the claim rests on: the combined run, both bonuses off (sham for gate 1),
  L's off and D1's off. Four different seeds, drawn with the hash of the batch's result file.
- **Not covered:** decision 35's reseeded runs and gate 1's scaled arm. Result 1 doesn't use either.
- **How:** the batch's own code, in a scratch folder with links to the other runs it needs. Gate 1's whole result file for the
  seed is written again too, and has to match.
- **What counts as the same, and what a difference means:** as above. A deleted checkpoint is compared by the hash written down when it was
  deleted. A repeat that matches is deleted.

### One difference, 30 December, and its cause

Three of the eight repeats had finished when the charger came out. Two were the same: both bonuses off on seed 2004, and L's off on seed
2007. **The third, the combined run on seed 2000, failed the check as written.** Its three kept checkpoints and its recorded hashes from step
40 on don't match byte for byte. Its scores, metrics and rollouts all do. Nothing else was run after this was seen.

**The numbers are the same and the packing isn't.** Every weight and every optimizer value in the three checkpoints is equal. Decision 35's
batch was stopped after about six minutes and resumed from its checkpoints. A checkpoint saved by a resumed run is laid out a
little differently, 128 bytes longer. Loading the repeat's checkpoint once and saving it again gives the stored file exactly, byte for byte, at steps
30, 170 and 200. The 15 deleted checkpoints from step 40 on can only be compared by hash, so for them this is inferred.

So the training repeated exactly and the check was too strict about the file. The rule isn't changed here. Comparing checkpoints by
what is in them needs Akchhya's approval, and until then this counts as a failed check with a known cause.

### Deviation, 30 December: checkpoints are compared by what is in them

Approved by Akchhya after the difference above was seen and explained, and before the other repeats finished. **Old rule:** checkpoints
byte for byte. **New rule, for these eight repeats:** every tensor and value in a kept checkpoint has to be equal, whatever the file's layout. Scores and
metrics still have to match byte for byte, and rollouts by content. The hashes of deleted checkpoints are let through only if every kept checkpoint is
equal and at least one was packed differently; then they aren't evidence either way. The table marks each run this
applied to. The 66 repeats of the five batches all passed the old rule and are not affected.

**Made more exact later the same day**, on Akchhya's ruling, while the seven other repeats were running and before any had finished:

- Every value saved in a checkpoint is compared: the weights, both Adam moments, the step counters and the optimizer's settings. She also
  asked for the random-number states. There are none to compare: a checkpoint doesn't hold any, because each step's prompts and sampling draws are
  made from the seed and the step number. A wrong draw would show up in the rollouts, which are compared.
- The byte comparison stays in the table as a secondary check, labelled "files differ, contents identical".
- Seed 2000's first result stays recorded as failed, with its cause.

### Outcome of the eight, 30 December

**All eight came out the same in every saved value** ([results/headline_reruns.md](../../results/headline_reruns.md)): four behind README result 1
and four behind gate 1. Seven also have byte-identical checkpoint files. The eighth is seed 2000's combined run, whose first
failure stays on record above. Decision 35's reseeded runs and gate 1's scaled arm weren't covered, and it was all on the same Mac.
