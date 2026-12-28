"""The table's counts have to give the power they promise, checked by simulating the experiment."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reruns_needed as rr  # noqa: E402


@pytest.mark.parametrize("size", [2.0, 1.0, 0.5, 0.25])
def test_the_count_gives_its_power_and_one_fewer_does_not(size):
    n = rr.runs_needed(size, 0.8)
    assert rr.chance(size, n) >= 0.8 > rr.chance(size, n - 1)


def test_the_power_is_what_a_simulated_study_finds():
    n = rr.runs_needed(1.0, 0.8)
    x = np.random.default_rng(0).normal(1.0, 1.0, (20000, n))
    low = x.mean(1) - stats.t.ppf(0.975, n - 1) * x.std(1, ddof=1) / n**0.5
    assert (low > 0).mean() == pytest.approx(rr.chance(1.0, n), abs=0.01)


def test_smaller_effects_and_more_power_cost_more():
    counts = [rr.runs_needed(s) for s in rr.SIZES]
    assert counts == sorted(counts)
    assert rr.runs_needed(0.5, 0.9) > rr.runs_needed(0.5, 0.8)


def test_the_shortcut_for_tiny_effects_joins_up():
    just_above, just_below = rr.runs_needed(0.0397), rr.runs_needed(0.0396)
    assert just_above <= just_below <= just_above * 1.01
