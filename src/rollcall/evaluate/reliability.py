"""How reliable is a ground truth that is itself measured by retraining?

The method from blameworthy: treat each rerun of a counterfactual as a noisy measurement of the
item's true effect. Correlate the mean of one half of the reruns with the mean of the other half
across items, step that down to the reliability of a single rerun with Spearman-Brown, and from
there predict how many reruns reach a target. The prediction is checked against halves that were
not used to make it.

`truth` throughout is an (items, reruns) array: one row per rollout or subset, one column per
independent rerun under a fresh nuisance seed.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


def pearson_scale(spearman: float | np.ndarray) -> float | np.ndarray:
    """A rank correlation put on the Pearson scale: 2 sin(pi rho_s / 6), exact for normal data.

    Spearman-Brown is a formula for Pearson reliabilities. Fed a Spearman correlation it runs low,
    because rho_s < rho for normal data (rho_s = 6/pi asin(rho / 2)): simulated at a true
    single-rerun reliability of 0.30 with 300 items and 6 reruns, the uncorrected estimate averaged
    0.284 and its 95% interval covered the truth 94% of the time, which would let A1 ("below 0.3")
    pass too easily. Corrected, 0.300 and 96% (scripts/truth_power.py, docs/decisions/0010).
    """
    return 2 * np.sin(np.pi * np.asarray(spearman) / 6)


def _corr(a: np.ndarray, b: np.ndarray, rank: bool) -> float:
    """Correlation on the Pearson scale; with `rank`, computed from ranks and converted, which
    keeps Spearman's robustness to a few huge effects without its bias under Spearman-Brown."""
    if rank:
        rho = stats.spearmanr(a, b).statistic  # pyright: ignore[reportAttributeAccessIssue]
        return float(pearson_scale(float(rho)))
    return float(np.corrcoef(a, b)[0, 1])


def step_up(single: float, k: float) -> float:
    """Spearman-Brown: reliability of the mean of k measurements, from that of one."""
    return k * single / (1 + (k - 1) * single)


def step_down(reliability: float, k: float) -> float:
    """The inverse: reliability of one measurement, from that of a mean of k."""
    return reliability / (k - (k - 1) * reliability)


def reruns_needed(single: float, target: float = 0.8) -> float:
    """How many reruns a mean needs to reach `target`. Infinite when one rerun carries no signal."""
    if single <= 0:
        return float("inf")
    return target * (1 - single) / (single * (1 - target))


@dataclass(frozen=True)
class Reliability:
    single: float  # reliability of one rerun
    halves: float  # correlation between the two half-means it was derived from
    reruns_for_target: float
    interval: tuple[float, float]  # bootstrap over items, for `single`


def split_half(
    truth: np.ndarray,
    rank: bool = True,
    target: float = 0.8,
    splits: int = 200,
    boot: int = 500,
    seed: int = 0,
) -> Reliability:
    """Single-rerun reliability, averaged over random splits of the reruns into two halves."""
    items, reruns = truth.shape
    if reruns < 2:
        raise ValueError("reliability needs at least two reruns per item")
    rng = np.random.default_rng(seed)
    half = reruns // 2

    def estimate(rows: np.ndarray) -> tuple[float, float]:
        rs = []
        for _ in range(splits):
            order = rng.permutation(reruns)
            a = truth[rows][:, order[:half]].mean(1)
            b = truth[rows][:, order[half : 2 * half]].mean(1)
            rs.append(_corr(a, b, rank))
        r = float(np.mean(rs))
        return r, step_down(r, half) if r > -1 else float("nan")

    r, single = estimate(np.arange(items))
    draws = [estimate(rng.integers(0, items, items))[1] for _ in range(boot)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return Reliability(single, r, reruns_needed(single, target), (float(low), float(high)))


def check_prediction(
    truth: np.ndarray, fit_reruns: int, rank: bool = True, seed: int = 0
) -> tuple[float, float]:
    """Predict the agreement of two means of the held-out reruns, then measure it.

    The single-rerun reliability is estimated from the first `fit_reruns` columns only. The rest
    are split into two equal halves, and the correlation between their means is what Spearman-Brown
    predicts and what is then measured. Returns (predicted, measured).
    """
    fit, held = truth[:, :fit_reruns], truth[:, fit_reruns:]
    k = held.shape[1] // 2
    if k < 1:
        raise ValueError("leave at least two reruns out of the fit")
    single = split_half(fit, rank=rank, boot=1, seed=seed).single
    measured = _corr(held[:, :k].mean(1), held[:, k : 2 * k].mean(1), rank)
    return step_up(single, k), measured


def noise_ceiling(single: float) -> float:
    """The best correlation any method could reach against one rerun of the truth.

    A method that knew the true effects exactly would still only correlate at the square root of
    the truth's reliability with one noisy measurement of them.
    """
    return float(np.sqrt(max(single, 0.0)))


def corrected(score: float, truth_reliability: float) -> float:
    """A method's correlation with the truth, corrected for the truth's own noise."""
    return score / noise_ceiling(truth_reliability) if truth_reliability > 0 else float("nan")
