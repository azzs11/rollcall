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


def correlation(a: np.ndarray, b: np.ndarray, rank: bool) -> float:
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


def resample(rng: np.random.Generator, items: int, clusters: np.ndarray | None) -> np.ndarray:
    """Bootstrap row indices. With `clusters`, whole clusters are drawn with replacement.

    Truth items from one step share their reference continuation and the policy they were masked
    from, so they are not independent; resampling them one by one would make every interval too
    narrow. Steps are the clusters.
    """
    if clusters is None:
        return rng.integers(0, items, items)
    labels = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in labels]
    return np.concatenate([members[i] for i in rng.integers(0, len(labels), len(labels))])


def split_half(
    truth: np.ndarray,
    rank: bool = True,
    target: float = 0.8,
    splits: int = 200,
    boot: int = 500,
    seed: int = 0,
    clusters: np.ndarray | None = None,
) -> Reliability:
    """Single-rerun reliability, averaged over random splits of the reruns into two halves. The
    interval resamples items, or whole clusters of them when `clusters` is given."""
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
            rs.append(correlation(a, b, rank))
        r = float(np.mean(rs))
        return r, step_down(r, half) if r > -1 else float("nan")

    r, single = estimate(np.arange(items))
    draws = [estimate(resample(rng, items, clusters))[1] for _ in range(boot)]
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
    measured = correlation(held[:, :k].mean(1), held[:, k : 2 * k].mean(1), rank)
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


@dataclass(frozen=True)
class WithinSteps:
    single: float  # single-rerun reliability from rank agreement inside steps only
    steps: int  # steps with enough items to rank
    items: int


def within_steps(
    truth: np.ndarray, steps: np.ndarray, splits: int = 200, seed: int = 0, min_items: int = 4
) -> WithinSteps:
    """Split-half reliability computed only from comparisons between items of the same step.

    Anything that is the same for every item of a step, whether stable across reruns (larger
    effects early in the window) or redrawn each rerun (the shared reference), says nothing about
    telling one rollout from another. Each half-mean is centred on its step's mean, which removes
    both, and one correlation is taken over all centred items, put on the Pearson scale and stepped
    down, as `split_half` does with the pooled figure. Centring shrinks signal and noise by the same
    factor, so the ratio Spearman-Brown needs is kept; averaging correlations computed separately
    inside small steps would not be, since each is biased toward zero.
    """
    items, reruns = truth.shape
    if len(steps) != items or reruns < 2:
        raise ValueError("one step label per item and at least two reruns")
    groups = [np.flatnonzero(steps == s) for s in np.unique(steps)]
    groups = [g for g in groups if len(g) >= min_items]
    if not groups:
        raise ValueError(f"no step has {min_items} items to rank")

    def centred(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x[g] - x[g].mean() for g in groups])

    rng = np.random.default_rng(seed)
    half = reruns // 2
    estimates = []
    for _ in range(splits):
        order = rng.permutation(reruns)
        a = truth[:, order[:half]].mean(1)
        b = truth[:, order[half : 2 * half]].mean(1)
        estimates.append(correlation(centred(a), centred(b), rank=True))
    return WithinSteps(step_down(float(np.nanmean(estimates)), half), len(groups),
                       sum(map(len, groups)))  # fmt: skip


@dataclass(frozen=True)
class Pairs:
    single: float  # single-rerun rank reliability on the Pearson scale
    interval: tuple[float, float]  # bootstrap over items, or over clusters of them


def rerun_pairs(
    truth: np.ndarray, boot: int = 500, seed: int = 0, clusters: np.ndarray | None = None
) -> Pairs:
    """Single-rerun rank reliability measured directly: the rank correlation between two single
    reruns, averaged over every pair of reruns, each put on the Pearson scale.

    `split_half` reaches the same quantity by correlating means of half the reruns and stepping
    down with Spearman-Brown. That step assumes rerun noise averages the way Gaussian noise does.
    Heavy-tailed noise does not: a mean of three reruns is much closer to Gaussian than one rerun,
    so its ranks are relatively more reliable than Spearman-Brown allows, and the step-down lands
    below the single-rerun value. Simulated at a variance ratio of 0.3 with Student t (3 df) truth,
    whose population rank reliability is 0.32, the split-half called it "below 0.3" in 41% of runs
    (scripts/decidable.py). Here nothing is stepped down, so there is nothing to get wrong that way.
    """
    items, reruns = truth.shape
    if reruns < 2:
        raise ValueError("rerun pairs need at least two reruns per item")
    upper = np.triu_indices(reruns, 1)

    def estimate(rows: np.ndarray) -> float:
        ranks = stats.rankdata(truth[rows], axis=0)
        rho = np.corrcoef(ranks.T)[upper]
        return float(np.mean(pearson_scale(rho)))

    rng = np.random.default_rng(seed)
    draws = [estimate(resample(rng, items, clusters)) for _ in range(boot)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return Pairs(estimate(np.arange(items)), (float(low), float(high)))


@dataclass(frozen=True)
class Components:
    single: float  # signal variance over signal plus noise variance, for one rerun
    noise_to_signal: float  # lambda: reruns needed for reliability r is lambda * r / (1 - r)
    interval: tuple[float, float]  # bootstrap over items, for `single`


def variance_components(
    truth: np.ndarray, boot: int = 500, seed: int = 0, clusters: np.ndarray | None = None
) -> Components:
    """Single-rerun reliability from the spread of reruns within items, as a check on `split_half`.

    One-way random effects (Shrout and Fleiss's ICC(1), the estimate Vary, Mousavi-Hosseini and
    Grosse use for retraining noise, arXiv 2611.19451): the noise variance is the mean variance
    across reruns within an item, and the signal variance is the variance of item means less the
    noise left in a mean of k reruns. It works on raw values, so it needs no Gaussian conversion,
    which `split_half` does need for its ranks: on heavy-tailed truth the two part ways
    (scripts/decidable.py, decision 18), and the gap is itself something to report.
    """
    items, reruns = truth.shape
    if reruns < 2:
        raise ValueError("variance components need at least two reruns per item")

    def estimate(rows: np.ndarray) -> tuple[float, float]:
        part = truth[rows]
        noise = float(part.var(1, ddof=1).mean())
        signal = float(part.mean(1).var(ddof=1)) - noise / reruns
        single = signal / (signal + noise) if signal + noise > 0 else float("nan")
        return single, (noise / signal if signal > 0 else float("inf"))

    single, ratio = estimate(np.arange(items))
    rng = np.random.default_rng(seed)
    draws = [estimate(resample(rng, items, clusters))[0] for _ in range(boot)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return Components(single, ratio, (float(low), float(high)))


@dataclass(frozen=True)
class Crossed:
    single: float  # one rerun on half the prompts, prompt quirks counted as noise
    interval: tuple[float, float]
    prompt_share: float  # share of the apparently stable signal that is the prompt set's
    ceiling: float  # the most any number of reruns can reach on one half of the prompts
    ceiling_full: float  # the same on all the prompts, where the quirk's variance halves


def crossed_components(
    half_a: np.ndarray, half_b: np.ndarray, boot: int = 500, seed: int = 0,
    clusters: np.ndarray | None = None,
) -> Crossed:  # fmt: skip
    """Reliability with the evaluation prompts treated as a source of noise too.

    `half_a` and `half_b` are truth (items x reruns) measured on two disjoint halves of the
    prompts. Every model answers the same prompts under the same noise, so whatever is peculiar to
    one prompt set is the same in every rerun: `split_half` counts it as signal, and averaging more
    reruns never removes it. Three variance components come from the two halves: rerun noise
    (spread across reruns within an item and half), the item-by-prompt-half quirk (spread between
    the halves' means beyond what rerun noise explains) and the item effect itself (the rest).

    `single` is item / (item + quirk + noise) for one rerun on half the prompts, a lower bound for
    the full set, while `split_half` is an upper bound. Spearman-Brown does not apply here: the
    quirk does not shrink with reruns, so the most a mean of any number of reruns can reach on one
    half is item / (item + quirk), reported as `ceiling`. A target reliability above it cannot be
    reached by rerunning, only by scoring on more prompts. On the full set the two halves' quirks
    average, halving their variance, so `ceiling_full` is item / (item + quirk / 2).
    """
    items, reruns = half_a.shape

    def estimate(rows: np.ndarray) -> tuple[float, float, float, float]:
        a, b = half_a[rows], half_b[rows]
        noise = float(np.concatenate([a.var(1, ddof=1), b.var(1, ddof=1)]).mean())
        cells = np.stack([a.mean(1), b.mean(1)], 1)
        quirk = max(float(cells.var(1, ddof=1).mean()) - noise / reruns, 0.0)
        item = max(float(cells.mean(1).var(ddof=1)) - quirk / 2 - noise / (2 * reruns), 0.0)
        total = item + quirk + noise
        stable = item + quirk
        return (item / total if total > 0 else float("nan"),
                quirk / stable if stable > 0 else float("nan"),
                item / stable if stable > 0 else float("nan"),
                item / (item + quirk / 2) if item + quirk > 0 else float("nan"))  # fmt: skip

    single, share, ceiling, ceiling_full = estimate(np.arange(items))
    rng = np.random.default_rng(seed)
    draws = [estimate(resample(rng, items, clusters))[0] for _ in range(boot)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return Crossed(single, (float(low), float(high)), share, ceiling, ceiling_full)
