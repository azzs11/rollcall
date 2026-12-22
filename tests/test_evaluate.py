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
