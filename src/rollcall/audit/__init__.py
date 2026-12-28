"""Validity checks over every stored run, result file and claim, run as `just audit`.

A hard check blocks a new run's result. On runs that already existed when a check was written it
only gives a label, reported beside the result (ruling of 28 December 2026). A flag blocks nothing.

This package reads runs and results and trains nothing. It sits outside the folders
`truth.causal.code_print` hashes, so changing a check never makes a stored run look stale.
"""

from dataclasses import dataclass
from typing import Literal

Level = Literal["hard", "flag", "gap"]


@dataclass(frozen=True)
class Finding:
    """Something a check found. A `gap` is a check that could not be made on this subject."""

    check: str
    level: Level
    subject: str
    detail: str


def line(rows: list[list], head: list[str]) -> list[str]:
    """A Markdown table."""
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows)]  # fmt: skip
