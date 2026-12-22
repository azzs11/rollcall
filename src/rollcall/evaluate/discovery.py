"""When a method says it is confident, and how often that is wrong (plan 5.2 and 5.6).

A ranking always has a top, so "the method found the planted set" needs a line a rollout must
cross. The line has to be one number used unchanged for every behavior, but the raw scores of
different queries differ in scale by orders of magnitude (a log-probability of one token against
a sum over slots), so it is drawn on a robust z: within each step, the score less the step's
median, over 1.4826 times the step's median absolute deviation. Median and MAD, not mean and
standard deviation, because a planted set is exactly a handful of extreme scores, and those would
inflate a standard deviation and hide themselves. Within a step because a step's rollouts share
weights, so a whole step can sit high or low without any rollout in it standing out.

N is never rewarded and its causes are checked by retraining, so every rollout a method is
confident about on N is a false discovery. Counted at the same line on L, D1 or D2, that gives a
target-decoy estimate of the false-discovery rate there (Elias and Gygi, 2007, from proteomics):
expected false discoveries on the target are about the decoy's discovery rate times the target's
pool. It assumes a non-causal rollout's z has the same tail under either query. Robust z matches
their centre and spread; it cannot match their tails, which is why the decoy's own discovery rate
is reported beside every estimate rather than folded into it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

MAD_TO_SD = 1.4826  # makes the MAD estimate the standard deviation when scores are Gaussian


def robust_z(scores: Sequence[float], steps: Sequence[int]) -> np.ndarray:
    """Each score as a robust z within its step. A step whose scores all tie gets z = 0 for every
    rollout: nothing in it stands out."""
    s = np.asarray(scores, dtype=float)
    k = np.asarray(steps)
    if len(s) != len(k):
        raise ValueError("one step per score")
    z = np.zeros_like(s)
    for step in np.unique(k):
        at = k == step
        centre = np.median(s[at])
        spread = MAD_TO_SD * np.median(np.abs(s[at] - centre))
        if spread > 0:
            z[at] = (s[at] - centre) / spread
    return z


@dataclass(frozen=True)
class Discoveries:
    threshold: float
    target: int  # rollouts above the line on the behavior being scored
    target_pool: int
    decoy: int  # rollouts above the same line on N
    decoy_pool: int

    @property
    def decoy_rate(self) -> float:
        return self.decoy / self.decoy_pool

    @property
    def fdr(self) -> float:
        """Estimated share of the target's discoveries that are false, capped at one. Undefined
        (nan) when the method is confident about nothing."""
        if self.target == 0:
            return float("nan")
        return min(1.0, self.decoy_rate * self.target_pool / self.target)


def discoveries(target_z: np.ndarray, decoy_z: np.ndarray, threshold: float) -> Discoveries:
    """One-sided: confident means the method says the rollout raised the behavior by more than
    `threshold` robust standard deviations, which is the direction the planted bonus pushed."""
    return Discoveries(
        threshold,
        int((target_z > threshold).sum()),
        len(target_z),
        int((decoy_z > threshold).sum()),
        len(decoy_z),
    )
