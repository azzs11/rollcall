"""The LDS reads a subset's prediction with the sign the truth has, and corrects for noise."""

import numpy as np
import pytest
from scipy import stats

from rollcall.evaluate.lds import debiased_spearman, lds, predicted_change


def _setup(rng, steps=10, per_step=64, subsets_per_step=20, share=0.5):
    effect = {(s, i): float(rng.normal()) for s in range(steps) for i in range(per_step)}
    subsets = []
    for s in range(steps):
        for _ in range(subsets_per_step):
            chosen = rng.choice(per_step, int(per_step * share), replace=False)
            subsets.append([(s, int(i)) for i in chosen])
    # masking rollouts that raised the behavior lowers it: truth is minus their summed effect
    clean = np.array([-sum(effect[r] for r in sub) for sub in subsets])
    return effect, subsets, clean


def test_a_method_that_knows_the_effects_scores_one_on_clean_truth():
    rng = np.random.default_rng(0)
    effect, subsets, clean = _setup(rng)
    out = lds(effect, subsets, clean[:, None].repeat(2, 1), truth_reliability=1.0, boot=50)
    assert out.observed > 0.999
    assert np.allclose(predicted_change(effect, subsets), clean)


def test_flipping_the_sign_of_a_method_flips_its_lds():
    rng = np.random.default_rng(1)
    effect, subsets, clean = _setup(rng)
    flipped = {r: -v for r, v in effect.items()}
    assert lds(flipped, subsets, clean[:, None], 1.0, boot=20).observed < -0.999


def test_correcting_for_truth_noise_recovers_the_clean_correlation():
    rng = np.random.default_rng(2)
    effect, subsets, clean = _setup(rng, steps=20, subsets_per_step=50)
    reruns = 3
    noise_sd = clean.std() * np.sqrt(reruns)  # reliability of the 3-rerun mean is 0.5
    truth = clean[:, None] + rng.normal(size=(len(clean), reruns)) * noise_sd
    out = lds(effect, subsets, truth, truth_reliability=0.5, boot=50)
    assert abs(out.observed - np.sqrt(0.5)) < 0.05
    assert abs(out.corrected - 1.0) < 0.07
    assert out.interval[0] < out.observed < out.interval[1]


def test_a_subset_spanning_two_steps_is_refused():
    with pytest.raises(ValueError):
        lds({(0, 0): 1.0, (1, 0): 1.0}, [[(0, 0), (1, 0)]], np.zeros((1, 2)), 1.0)


def test_debiased_spearman_is_unbiased_where_the_plain_one_is_not():
    rng = np.random.default_rng(5)
    rho, m = 0.5, 10
    population = 6 / np.pi * np.arcsin(rho / 2)
    plain, debiased = [], []
    for _ in range(6000):
        x = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], m)
        plain.append(stats.spearmanr(x[:, 0], x[:, 1]).statistic)  # pyright: ignore
        debiased.append(debiased_spearman(x[:, 0], x[:, 1]))
    assert population - np.mean(plain) > 0.03
    assert abs(np.mean(debiased) - population) < 0.012
