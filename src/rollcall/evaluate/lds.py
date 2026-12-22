"""A method against group-subset truth (A2): the linear datamodeling score, per behavior.

A method scores each rollout by the rise in the behavior it predicts the rollout caused. If those
effects add, masking a subset should change the behavior by minus the sum of its rollouts' scores,
and the truth engine measures exactly that change for every subset (masked minus reference, so a
subset of rollouts that raised the behavior has a negative truth). The LDS is the rank correlation
of prediction with truth across subsets, put on the Pearson scale like every other correlation
here (decision 10).

The truth is a mean of a few reruns and carries their noise, which caps the correlation any method
can reach. `corrected` divides by the square root of the truth's reliability; which estimate of it
to pass in is decision 18's question, so it is an argument here and not chosen in this module.
Subsets at one step share that step's reference continuation, so the interval resamples steps,
not subsets.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from rollcall.evaluate.reliability import corrected, correlation, pearson_scale, resample

Rollout = tuple[int, int]


def predicted_change(scores: Mapping[Rollout, float], subsets: Sequence[Sequence[Rollout]]):
    """Minus the summed scores of each subset's rollouts, shape (subsets,)."""
    return np.array([-sum(scores[r] for r in s) for s in subsets], dtype=float)


def debiased_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Sample Spearman over M pairs without its finite-sample bias, as a U-statistic.

    Its expectation is ((M - 2) rho_s + 3 tau) / (M + 1), with tau Kendall's tau, so
    ((M + 1) r_s - 3 tau_a) / (M - 2) is unbiased for the population rho_s (Hoeffding; used for LDS
    by Vary, Mousavi-Hosseini and Grosse, arXiv 2611.19451). Checked by simulation in the tests,
    not taken on trust: at M = 10 and a Gaussian rho of 0.5 the plain mean is 0.44 against 0.48.
    At 100 subsets per seed the bias is about 0.005, so this is an option, not the default; it
    also adds variance."""
    m = len(a)
    if m < 3:
        raise ValueError("needs at least three subsets")
    # tau-b equals tau-a when nothing ties, as with continuous scores
    rs = stats.spearmanr(a, b).statistic  # pyright: ignore[reportAttributeAccessIssue]
    tau = stats.kendalltau(a, b, variant="b").statistic  # pyright: ignore[reportAttributeAccessIssue]
    return float(((m + 1) * rs - 3 * tau) / (m - 2))


@dataclass(frozen=True)
class LDS:
    observed: float  # rank correlation with the mean truth, on the Pearson scale
    interval: tuple[float, float]  # bootstrap over steps
    corrected: float  # observed over the square root of the truth's reliability


def lds(
    scores: Mapping[Rollout, float],
    subsets: Sequence[Sequence[Rollout]],
    truth: np.ndarray,
    truth_reliability: float,
    boot: int = 500,
    seed: int = 0,
    debias: bool = False,
) -> LDS:
    """`truth` is (subsets, reruns). `truth_reliability` is the reliability of its mean over all of
    its reruns, not of one rerun."""
    if len(subsets) != truth.shape[0]:
        raise ValueError("one truth row per subset")
    steps = {s[0][0] for s in subsets}
    if any({r[0] for r in s} != {s[0][0]} for s in subsets):
        raise ValueError("a group subset holds rollouts of one step")
    prediction = predicted_change(scores, subsets)
    target = truth.mean(1)

    def estimate(a: np.ndarray, b: np.ndarray) -> float:
        if debias:
            return float(pearson_scale(debiased_spearman(a, b)))
        return correlation(a, b, rank=True)

    observed = estimate(prediction, target)
    clusters = np.array([sorted(steps).index(s[0][0]) for s in subsets])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        rows = resample(rng, len(subsets), clusters)
        draws.append(estimate(prediction[rows], target[rows]))
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return LDS(observed, (float(low), float(high)), corrected(observed, truth_reliability))
