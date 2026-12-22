import numpy as np
import pytest

from rollcall.evaluate.reliability import (
    check_prediction,
    corrected,
    noise_ceiling,
    reruns_needed,
    split_half,
    step_down,
    step_up,
)
from rollcall.evaluate.stats import detectable, equivalent, holm, paired, seeds_needed


def simulate(single: float, items=400, reruns=16, seed=0) -> np.ndarray:
    """Measurements whose one-rerun reliability is exactly `single` in expectation."""
    rng = np.random.default_rng(seed)
    true = rng.normal(size=(items, 1))
    noise = rng.normal(scale=np.sqrt((1 - single) / single), size=(items, reruns))
    return true + noise


def test_spearman_brown_round_trips():
    assert step_down(step_up(0.3, 8), 8) == pytest.approx(0.3)
    assert step_up(0.5, 1) == 0.5
    assert reruns_needed(0.5, 0.8) == pytest.approx(4)
    assert reruns_needed(0.0) == float("inf")


@pytest.mark.parametrize("single", [0.1, 0.3, 0.7])
def test_recovers_a_known_reliability(single):
    est = split_half(simulate(single), rank=False, splits=50, boot=50)
    assert est.single == pytest.approx(single, abs=0.05)
    assert est.interval[0] <= single <= est.interval[1] + 0.02


def test_prediction_matches_held_out_halves():
    predicted, measured = check_prediction(simulate(0.2, reruns=24), fit_reruns=8, rank=False)
    assert measured == pytest.approx(predicted, abs=0.06)


def test_ceiling_and_correction():
    assert noise_ceiling(0.25) == pytest.approx(0.5)
    assert corrected(0.3, 0.25) == pytest.approx(0.6)


def test_paired_and_equivalence():
    rng = np.random.default_rng(1)
    zero = rng.normal(0, 0.05, size=40)
    assert equivalent(zero, margin=0.05)[0]
    assert not equivalent(zero + 0.2, margin=0.05)[0]
    shifted = paired(zero + 0.1)
    assert shifted.p < 0.01 and shifted.interval[0] > 0


def test_holm_steps_down():
    # thresholds 0.05/3, 0.05/2, 0.05/1 in order of p
    assert holm({"a": 0.001, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}
    assert holm({"a": 0.001, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}
    assert holm({"a": 0.06, "b": 0.001}) == {"b": True, "a": False}


def test_seed_count_and_detectable_effect_agree():
    n = seeds_needed(sd=0.15, effect=0.1)
    assert 18 <= n <= 22  # the normal approximation says 18; t adds a seed or two
    assert detectable(0.15, n) <= 0.1 < detectable(0.15, n - 1) + 1e-9


def test_detectable_effect_shrinks_with_more_seeds():
    assert detectable(0.15, 40) < detectable(0.15, 10)


def test_paired_bootstrap_covers_a_known_shift():
    import numpy as np

    from rollcall.evaluate.stats import paired_bootstrap

    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 400)
    result = paired_bootstrap(a + 0.3, a)
    assert abs(result.mean - 0.3) < 1e-9 and result.interval[0] <= 0.3 <= result.interval[1]
    null = paired_bootstrap(rng.normal(0, 1, 400), rng.normal(0, 1, 400))
    assert null.interval[0] < 0 < null.interval[1]
    with_gaps = paired_bootstrap(np.array([1.0, np.nan, 2.0, 3.0]), np.zeros(4))
    assert with_gaps.n == 3


def test_rank_reliability_is_unbiased_for_normal_effects():
    import numpy as np

    from rollcall.evaluate.reliability import split_half

    rng = np.random.default_rng(0)
    estimates = []
    for _ in range(40):
        effects = rng.standard_normal((300, 1))
        truth = effects + np.sqrt((1 - 0.3) / 0.3) * rng.standard_normal((300, 6))
        estimates.append(split_half(truth, rank=True, splits=10, boot=1).single)
    # uncorrected, the mean sat near 0.284; the spread of 40 means is about 0.004
    assert abs(np.mean(estimates) - 0.3) < 0.01


def test_step_level_differences_inflate_pooled_but_not_within_step_agreement():
    import numpy as np

    from rollcall.evaluate.reliability import split_half, within_steps

    rng = np.random.default_rng(3)
    steps = np.repeat(np.arange(10), 30)
    # most of the true effect is which step a rollout came from; within a step, little signal
    step_effect = 3.0 * rng.standard_normal(10)[steps][:, None]
    rollout_effect = rng.standard_normal((300, 1))
    noise = np.sqrt((1 - 0.2) / 0.2) * rng.standard_normal((300, 6))
    # each rerun's reference noise is shared by a step's items: it only adds noise across halves
    shared = rng.standard_normal((10, 6))[steps]
    truth = step_effect + rollout_effect + noise + shared
    pooled = split_half(truth, rank=True, splits=20, boot=1).single
    inside = within_steps(truth, steps, splits=20).single
    assert pooled > 0.5  # mostly ranking steps
    # within steps, the rollout part alone; the shared noise is centred away
    assert abs(inside - 0.2) < 0.07


def test_within_step_reliability_is_unbiased_with_few_items_per_step():
    import numpy as np

    from rollcall.evaluate.reliability import within_steps

    found = []
    for rep in range(40):
        rng = np.random.default_rng(rep)
        steps = np.repeat(np.arange(75), 4)
        effects = rng.standard_normal((300, 1)) + 2 * rng.standard_normal(75)[steps][:, None]
        noise = np.sqrt(0.7 / 0.3) * rng.standard_normal((300, 6))
        found.append(within_steps(effects + noise, steps, splits=10).single)
    # averaging correlations inside four-item steps gave about 0.21 here
    assert abs(np.mean(found) - 0.3) < 0.02


def test_a_step_whose_items_are_all_equal_does_not_poison_the_estimate():
    import numpy as np

    from rollcall.evaluate.reliability import within_steps

    rng = np.random.default_rng(0)
    steps = np.repeat(np.arange(20), 10)
    truth = rng.standard_normal((200, 1)) + rng.standard_normal((200, 6))
    truth[steps == 0] = 1.0
    assert np.isfinite(within_steps(truth, steps, splits=10).single)


def test_variance_components_recover_a_known_reliability():
    import numpy as np

    from rollcall.evaluate.reliability import variance_components

    found = []
    for rep in range(30):
        rng = np.random.default_rng(rep)
        truth = rng.standard_normal((300, 1)) + np.sqrt(0.7 / 0.3) * rng.standard_normal((300, 6))
        found.append(variance_components(truth, boot=20).single)
    assert abs(np.mean(found) - 0.3) < 0.02
    # lambda is noise over signal: 0.7 / 0.3
    rng = np.random.default_rng(0)
    big = rng.standard_normal((2000, 1)) + np.sqrt(0.7 / 0.3) * rng.standard_normal((2000, 6))
    one = variance_components(big, boot=5)
    assert abs(one.noise_to_signal - 0.7 / 0.3) < 0.3


def test_intervals_widen_when_items_cluster_by_step():
    import numpy as np

    from rollcall.evaluate.reliability import split_half, variance_components

    rng = np.random.default_rng(0)
    steps = np.repeat(np.arange(10), 30)
    # most of the stable signal is shared by a step's items, so there are really ten units, not 300
    effects = 2 * rng.standard_normal(10)[steps][:, None] + 0.5 * rng.standard_normal((300, 1))
    truth = effects + 2 * rng.standard_normal((300, 6))

    def width(interval):
        return interval[1] - interval[0]

    plain = split_half(truth, splits=10, boot=200).interval
    clustered = split_half(truth, splits=10, boot=200, clusters=steps).interval
    assert width(clustered) > 2 * width(plain)
    vc_plain = variance_components(truth, boot=200).interval
    vc_clustered = variance_components(truth, boot=200, clusters=steps).interval
    assert width(vc_clustered) > 2 * width(vc_plain)


def test_crossing_prompts_strips_signal_that_belongs_to_the_prompt_set():
    import numpy as np

    from rollcall.evaluate.reliability import crossed_components, split_half

    found, shares, plain = [], [], []
    for rep in range(20):
        rng = np.random.default_rng(rep)
        items = rng.standard_normal((300, 1))
        # each half of the prompts adds its own stable quirk per item, as large as the real effect
        quirk_a, quirk_b = rng.standard_normal((300, 1)), rng.standard_normal((300, 1))
        noise = np.sqrt(0.7 / 0.3)
        half_a = items + quirk_a + noise * rng.standard_normal((300, 6))
        half_b = items + quirk_b + noise * rng.standard_normal((300, 6))
        crossed = crossed_components(half_a, half_b, boot=2)
        found.append(crossed.single)
        shares.append(crossed.prompt_share)
        plain.append(split_half(half_a, splits=10, boot=2).single)
    # ordinary split-half on one prompt half sees item + quirk as signal: (1 + 1) / (2 + 7/3)
    assert abs(np.mean(plain) - 2 / (2 + 0.7 / 0.3)) < 0.04
    # crossed counts the quirk as noise: 1 / (1 + 1 + 7/3)
    assert abs(np.mean(found) - 1 / (2 + 0.7 / 0.3)) < 0.03
    assert abs(np.mean(shares) - 0.5) < 0.1
    # however many reruns, one prompt set cannot get past item / (item + quirk) = 0.5
    assert abs(crossed.ceiling - 0.5) < 0.15
    # on all the prompts the quirk halves: 1 / (1 + 1/2)
    assert abs(crossed.ceiling_full - 2 / 3) < 0.15


def test_rerun_pairs_hit_rank_reliability_where_split_half_falls_short():
    """Gaussian truth: both rank estimators recover 0.3. Heavy-tailed truth: the population rank
    reliability of one rerun is above the variance ratio, rerun pairs find it, and the split-half's
    Spearman-Brown step-down lands below it (decision 18)."""
    import numpy as np
    from scipy import stats

    from rollcall.evaluate.reliability import pearson_scale, rerun_pairs, split_half

    def draw(rng, shape, heavy):
        return rng.standard_t(3, shape) / np.sqrt(3) if heavy else rng.standard_normal(shape)

    def truth(rng, n, heavy):
        return draw(rng, (n, 1), heavy) + np.sqrt(0.7 / 0.3) * draw(rng, (n, 6), heavy)

    rng = np.random.default_rng(0)
    huge = truth(rng, 200_000, heavy=True)
    population = float(pearson_scale(stats.spearmanr(huge[:, 0], huge[:, 1]).statistic))
    assert population > 0.31

    for heavy, target in ((False, 0.3), (True, population)):
        pairs, halves = [], []
        for rep in range(20):
            t = truth(np.random.default_rng(rep), 1000, heavy)
            pairs.append(rerun_pairs(t, boot=2).single)
            halves.append(split_half(t, splits=10, boot=2).single)
        assert abs(np.mean(pairs) - target) < 0.015
        if heavy:
            assert np.mean(halves) < target - 0.04
