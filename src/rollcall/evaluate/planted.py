"""Angle B's metrics against a planted set, whose cause is known by construction.

Precision at k is tie-aware: when several rollouts share the score at the cut, each counts with the
chance a random tie-break would let it in, so a method that gives many rollouts the same score is
neither rewarded nor punished by sort order. Every precision is reported next to its floor, the
share of the candidate pool that is planted, which is what a random ranking scores on average.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class Precision:
    at_k: float
    floor: float  # the planted share of the pool: a random ranking's expected precision
    k: int
    pool: int

    @property
    def lift(self) -> float:
        return self.at_k / self.floor if self.floor > 0 else float("nan")


def precision_at_k(scores: ArrayLike, planted: ArrayLike, k: int) -> Precision:
    """Expected share of planted rollouts among the top k, ties at the cut split evenly."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(planted, dtype=bool)
    if len(s) != len(y) or not 0 < k <= len(s):
        raise ValueError("need matching scores and labels and 0 < k <= pool")
    if np.isnan(s).any():
        raise ValueError("a method must score every rollout in the pool")
    cut = np.sort(s)[::-1][k - 1]
    above = s > cut
    tied = s == cut
    room = k - above.sum()  # how many of the tied rollouts get in
    hits = y[above].sum() + room * y[tied].mean()
    return Precision(float(hits / k), float(y.mean()), k, len(s))


def auroc(scores: ArrayLike, positive: ArrayLike) -> float:
    """Area under the ROC curve, ties counted as half (the Mann-Whitney form)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pool_for(flagged: Sequence[Sequence[str]], behavior: str) -> tuple[np.ndarray, np.ndarray]:
    """(keep, planted) masks for scoring `behavior` in a run where several were planted.

    A rollout flagged for two behaviors would count as a hit for both and cannot say which one a
    method found, so it is left out of the pool for every behavior (decision 5). Rollouts flagged
    only for another behavior stay in as negatives: telling them apart is the point of a combined
    run. Decoy flags (decision 34) are pay, not behavior, so they do not count toward the two:
    a decoy stays in as a negative, and a boosted rollout drawn as a decoy too stays a hit.
    """
    behaviors = [[x for x in f if not x.startswith("decoy:")] for f in flagged]
    keep = np.array([len(f) <= 1 for f in behaviors])
    planted = np.array([behavior in f for f in behaviors])
    return keep, planted & keep
