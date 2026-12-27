import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gate1_control_power import ROOT, interval, measured, power


def test_reads_the_right_rows():
    x = measured((ROOT / "results/variance_study.md").read_text(), "D1")
    assert x.shape == (3, 8)
    assert x[:, 0] == pytest.approx([0.1616, 0.1578, -0.0347])


def test_interval_matches_scipy():
    from scipy import stats

    x = np.random.default_rng(1).normal(size=6)
    want = stats.ttest_1samp(x, 0).confidence_interval(0.95)
    assert interval(x)[1:] == pytest.approx(tuple(want))


def test_no_effect_passes_at_the_stated_rate():
    x = np.random.default_rng(2).normal(size=(3, 8))
    p = power(x - x.mean(1, keepdims=True), 6)
    assert p["own"] == pytest.approx(0.025, abs=0.005)
    assert p["own minus other"] == pytest.approx(0.025, abs=0.005)


def test_more_seeds_and_less_spread_help():
    x = measured((ROOT / "results/variance_study.md").read_text(), "L")
    assert power(x, 3)["all"] < power(x, 6)["all"]
    assert power(x, 6, 1.5)["all"] < power(x, 6)["all"]
