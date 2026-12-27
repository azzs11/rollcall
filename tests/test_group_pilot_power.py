import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from group_pilot_power import SEEDS, clears, pairing, readings, reruns


def test_no_effect_clears_at_the_stated_rate():
    assert clears(0, 2) == pytest.approx(0.025, abs=1e-6)


def test_pairing_rates_match_simulated_runs():
    """Runs are a stream's shared draw plus their own noise, as in the design."""
    rng, kept, k = np.random.default_rng(0), 0.25, 4
    shared = rng.normal(size=(4000, SEEDS, k, 1)) * np.sqrt(1 - kept)
    x = shared + rng.normal(size=(4000, SEEDS, k, 2)) * np.sqrt(kept)
    between = 2 * x.mean(-1).var(-1, ddof=1).mean(-1)
    within = x.var(-1, ddof=1).mean((1, 2))
    from scipy import stats

    df = SEEDS * (k - 1), SEEDS * k
    said = np.mean(between / within > max(3, stats.f.ppf(0.975, *df)))
    assert said == pytest.approx(pairing(kept, k)[0], abs=0.03)


def test_an_effect_as_large_as_the_noise_needs_eight_reruns():
    assert 7 < reruns(1, 1) < 8


def test_readings_tell_nothing_from_a_large_effect():
    none, large = readings(0, 300), readings(2.5, 300)
    assert none["usable"] < 0.02 and none["too small"] > 0.85
    assert large["usable"] > 0.95 and large["too small"] < 0.01
