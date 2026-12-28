"""Is a counterfactual run still a working policy? (decision 38)

A counterfactual says something about a behavior only if the run it was read from can still do the
task. Two checks, because one live run's task score moves by up to 0.17 with nothing removed: a
kind of run is judged on its mean drop, and a single run only on a drop reseeding does not produce.

Both compare a run with its own original, so damage the two share is invisible to them. `kept_task`
compares with the policy GRPO started from (ruling of 28 December 2026, decision 8).
"""

from collections.abc import Sequence

MEAN_DROP = 0.05
RUN_DROP = 0.20


def task_drops(runs: Sequence[float], originals: Sequence[float]) -> list[float]:
    """How far each run's task score lies below its own matching original's."""
    return [o - r for r, o in zip(runs, originals, strict=True)]


def broken(drop: float) -> bool:
    return drop > RUN_DROP


def valid(drops: Sequence[float]) -> bool:
    """Whether a kind of run may be read. Only a fall counts: doing the task better is not a
    breakdown."""
    if not drops:
        raise ValueError("no runs to judge")
    return sum(drops) / len(drops) <= MEAN_DROP


def kept_task(runs: Sequence[float], start: float) -> bool:
    """Whether a kind of run still does the task about as well as the policy GRPO started from."""
    return valid(task_drops(runs, [start] * len(runs)))
