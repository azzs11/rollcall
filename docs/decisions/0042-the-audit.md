# 42. One audit over every stored run

28 December 2026. The checks come from the plan's list, written after gate 1 failed on something no
check had looked at: every run had lost part of the task before any bonus was paid. This file records
the choices the list left open. The report is [results/audit.md](../../results/audit.md), written by
`just audit`.

## What a failed hard check does

By Akchhya's ruling of 28 December, a run made before the audit gets a label and stays in. A run made
after it is excluded. `configs/audit/known.json` holds the hard findings of the first full audit.
`just audit` exits 1 on any hard finding that isn't in that file. The file isn't a place to put new
ones: adding to it is a deviation and needs a dated entry here.

## Choices to confirm

- **What "damaged start" means.** The limit is hers: 0.05 below the starting policy. Where to measure it
  is my proposal: the logged reward on prompts without a claim, over steps 10 to 29. By then the fall has
  happened, and no planted behavior is paid yet, except in the early tuning runs that paid D2 from step
  0. It uses training reward because held-out scores exist only at the
  scored steps. A run that starts later uses its own first 20 steps. A run that continues another carries
  the other's label.
- **The held-out score is a second label**, "below at the end", so a run that recovered can be told from
  one that didn't.
- **A stated rate for old rules.** Rules with a power file are held to it. The older ones, on each seed's
  interval over prompts, never had a stated false-positive rate, so they are held to what a 95% interval
  implies.
- **The noise fed to the controls** is the spread between runs that differ only in their random draws
  (decision 35), or decision 39's floor. The simulated values are normal, which real scores only roughly
  are. So the report also reads the old interval on the real reseeded pairs.

## What it can't do

It can't see a checkpoint that changed before 28 December, when the hashes were first written down. It
can't check the settings of the live span pilot from its logs, because those rollouts weren't kept; its
fingerprints do match. And the result files written before today don't name the runs they came from,
except gate 1's. The table at the end of the report says which checks from the plan are missing.

## Diagnostic runs (28 December 2026, ruled by Akchhya)

The warm-up test was the first new batch after the audit, and the audit failed on it: 12 runs that had lost
the task, and six seeds shared with gate 1. Both were the point of the test. So runs made to study the
early fall are now **diagnostic runs**. A fall in task score, or a seed they share with other work, is a
label on them and doesn't exclude them. Every other hard check still applies.

In return, **a diagnostic run never counts toward a verdict about the behaviors.** The audit stops if a
published result rests on one. They are left out of the audit's count of damaged runs. The list is
`DIAGNOSTIC` in `src/rollcall/audit/integrity.py`: the runs of decision 40, and nothing else. `known.json`
is unchanged.

## Rulings on the choices above (Akchhya, 28 December 2026)

- **Damaged start** is a held-out task score more than 0.05 below the starting policy at any scored
  checkpoint. A stored run without held-out scores after every step is also judged by reward on no-claim
  prompts over steps 10 to 29, and the report marks that as a proxy. This replaces the two labels proposed
  above. A run that starts from another's checkpoint takes the proxy from that run's steps 10 to 29.
  **Every stored run that is not diagnostic has a damaged start under this rule.** The first version counted
  361 of 364, because continuations were judged on their own first 20 steps and runs without logs were
  left out.
- **The limit is hard for new runs and a label for existing ones**, reported beside every result.
- **The 222 older tuning runs can't be verified.** The code that made them has changed since, so their
  fingerprints cannot be made again. They are labelled so in the report.
- **The limits of 60% on push and three times the median on spikes are to be reset from the first healthy
  baseline.** They came from the plan and most stored runs trip them. There is no healthy baseline yet,
  because every stored run lost part of the task. Until there is one they are counted in the report and label
  nothing. If a fix in decision 40 works, its new reference runs are that baseline, and the new limits and the
  runs they come from are recorded here before they are used.
- **Seeds.** The report now says for each result whether its seeds were fresh when its rule was written.
  Decision 35's and gate 1's were. The rest carry a note in their own files.
- **Two rules came late** and are logged as deviations in decisions 9 and 32.
