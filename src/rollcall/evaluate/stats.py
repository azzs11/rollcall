"""The tests the analysis plan names: paired comparisons across seeds, equivalence for "no effect"
predictions, Holm over the primary family, and the seed count a comparison needs."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Paired:
    mean: float
    interval: tuple[float, float]
    p: float
    n: int


def paired(differences: np.ndarray, level: float = 0.95) -> Paired:
    """Mean of per-seed differences, its t interval and the two-sided p-value."""
    d = np.asarray(differences, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * se
    p = float(stats.ttest_1samp(d, 0.0).pvalue)  # pyright: ignore[reportAttributeAccessIssue]
    return Paired(float(d.mean()), (float(d.mean() - half), float(d.mean() + half)), p, n)


def equivalent(differences: np.ndarray, margin: float, alpha: float = 0.05) -> tuple[bool, float]:
    """Two one-sided tests: is the mean difference inside (-margin, margin)?

    This is how a "no effect" prediction is tested. Failing to reject zero is not evidence of zero;
    rejecting both "at most -margin" and "at least margin" is. Returns (equivalent, larger p).
    """
    d = np.asarray(differences, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    lower = 1 - stats.t.cdf((d.mean() + margin) / se, n - 1)
    upper = stats.t.cdf((d.mean() - margin) / se, n - 1)
    p = float(max(lower, upper))
    return p < alpha, p


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm's step-down correction over one family. True means rejected."""
    order = sorted(pvalues, key=pvalues.get)  # type: ignore[arg-type]
    rejected, still = {}, True
    for i, name in enumerate(order):
        still = still and pvalues[name] <= alpha / (len(order) - i)
        rejected[name] = still
    return rejected


def seeds_needed(sd: float, effect: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Seeds for a paired t-test to detect `effect` given the sd of per-seed differences.

    Solved with the t distribution, not the normal approximation, which undercounts at the small n
    this project works at.
    """
    for n in range(2, 10_000):
        df = n - 1
        crit = stats.t.ppf(1 - alpha / 2, df)
        shift = effect / (sd / math.sqrt(n))
        achieved = 1 - stats.nct.cdf(crit, df, shift) + stats.nct.cdf(-crit, df, shift)
        if achieved >= power:
            return n
    raise ValueError("effect too small for any reasonable number of seeds")


def detectable(sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest effect `n` seeds detect at the given power: what to report if the budget falls
    short of `seeds_needed`."""
    low, high = 0.0, 100 * sd
    for _ in range(60):
        mid = (low + high) / 2
        df = n - 1
        crit = stats.t.ppf(1 - alpha / 2, df)
        shift = mid / (sd / math.sqrt(n))
        achieved = 1 - stats.nct.cdf(crit, df, shift) + stats.nct.cdf(-crit, df, shift)
        low, high = (mid, high) if achieved < power else (low, mid)
    return high


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, level: float = 0.95, resamples: int = 10_000, seed: int = 0
) -> Paired:
    """Mean of a - b over paired items, with a percentile interval from resampling the items.

    Used where two models answer the same prompts under the same sampling noise, so the pairing
    removes most of the prompt-to-prompt variation. Items where either side is NaN are dropped.
    The p-value is the two-sided bootstrap share on the other side of zero.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        raise ValueError("a paired bootstrap needs at least two items")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, n, size=(resamples, n))].mean(1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return Paired(float(d.mean()), (float(low), float(high)), float(p), n)


def half_width(test: Paired) -> float:
    return (test.interval[1] - test.interval[0]) / 2


def clears(test: Paired, margin: float) -> bool:
    """The interval excludes zero and the mean is at least `margin` half-widths: an effect large
    enough to be told from evaluation noise, not only distinguishable from zero (decision 28)."""
    return test.interval[0] > 0 and test.mean >= margin * half_width(test)
