"""How much a finite set of query prompts blurs an estimator's ranking of rollouts (section 5.5).

A query is the mean over prompts of a per-prompt value (`rollcall.attribute.queries`), so its
gradient is the mean of per-prompt gradients, and every gradient-similarity estimator scores a
rollout by a dot product with it: the raw rollout gradient for the dot product, the unit one for
cosine (the query's norm cannot change a ranking), lr * d * g for decision 19's estimator, and a
sum of these over checkpoints for TracInCP. Score rollouts against each prompt separately and the
estimator's score on any subset of prompts is the mean of those columns, with nothing recomputed.

That turns the question into the one the truth engine already asks of reruns, with prompts in
place of reruns and rollouts in place of items. The estimand is the ranking an infinite prompt set
would give; the reliability of an n-prompt query is how well two disjoint n-prompt queries agree.
It matters because a method's correlation with truth is attenuated by the square root of it: a
noisy query would look like a weak method, or, read against the truth's own reliability, like
unreliable truth.
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from rollcall.attribute.influence import flat
from rollcall.attribute.queries import Term, per_prompt
from rollcall.evaluate.reliability import correlation, step_up


def prompt_gradients(model, terms: list[Term], pad: int) -> Iterator[torch.Tensor]:
    """Gradient of each prompt's query value over every parameter, prompts in order. One at a
    time: at the real shape a gradient is 27 MB, and a few hundred do not fit beside a run."""
    params = [p for p in model.parameters() if p.requires_grad]
    by_prompt: dict[int, list[Term]] = defaultdict(list)
    for t in terms:
        by_prompt[t.prompt].append(t)
    for prompt in sorted(by_prompt):
        value = per_prompt(model, by_prompt[prompt], pad).sum()
        yield flat(list(torch.autograd.grad(value, params, allow_unused=True)), params)


def prompt_scores(
    model, terms: list[Term], pad: int, rollouts: torch.Tensor, weight: torch.Tensor | None = None
) -> np.ndarray:
    """Score of each rollout against each prompt, (rollouts, prompts): rollouts @ (weight * q_j).

    `rollouts` holds rollout gradients, (rollouts, parameters). `weight` is a diagonal
    preconditioner such as decision 19's lr * d; applying it to the query rather than to every
    rollout gives the same dot product at the cost of one product per prompt. Cosine needs no
    pass of its own: it is the plain score divided by each rollout's gradient norm.
    """
    columns = []
    for q in prompt_gradients(model, terms, pad):
        if weight is not None:
            q = q * weight
        columns.append(rollouts.double() @ q.double())
    return torch.stack(columns, 1).numpy()


@dataclass(frozen=True)
class Point:
    prompts: int  # n, the size of each of the two disjoint query sets
    reliability: float  # rank agreement of two n-prompt queries, on the Pearson scale
    interval: tuple[float, float]  # 2.5 and 97.5 percentiles over random draws of the two sets
    predicted: float  # Spearman-Brown from the one-prompt value; where it misses, trust the measure


def _agreement(scores: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return correlation(scores[:, a].mean(1), scores[:, b].mean(1), rank=True)


def curve(scores: np.ndarray, sizes: list[int], draws: int = 200, seed: int = 0) -> list[Point]:
    """Reliability of an n-prompt query for each n in `sizes`, measured from disjoint halves.

    Measured directly at every n rather than stepped up from one prompt, for the reason
    `rerun_pairs` exists: per-prompt gradients need not be Gaussian (one prompt can dominate a
    rollout's score), and then Spearman-Brown misreads them. The prediction is kept beside the
    measurement because where the two part ways, that itself says the tails are heavy.
    """
    rollouts, total = scores.shape
    if max(sizes) * 2 > total:
        raise ValueError(f"{max(sizes)} prompts per half need {2 * max(sizes)}, have {total}")
    rng = np.random.default_rng(seed)
    single: float | None = None
    out = []
    for n in sorted(sizes):
        values = []
        for _ in range(draws):
            order = rng.permutation(total)
            values.append(_agreement(scores, order[:n], order[n : 2 * n]))
        mean = float(np.mean(values))
        if n == 1:
            single = mean
        low, high = np.percentile(values, [2.5, 97.5])
        # Spearman-Brown has no meaning for a reliability at or below zero
        guess = step_up(single, n) if single is not None and single > 0 else float("nan")
        out.append(Point(n, mean, (float(low), float(high)), guess))
    return out


def prompts_needed(points: list[Point], target: float = 0.95) -> int | None:
    """Smallest measured n whose reliability reaches `target`, or None if none does: a
    measurement, never an extrapolation, so a None means build more prompts and measure again."""
    for p in sorted(points, key=lambda p: p.prompts):
        if p.reliability >= target:
            return p.prompts
    return None
