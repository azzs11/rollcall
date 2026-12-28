"""The design's test has to stay quiet on an even cause and find a lumpy one."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import span_spread_power as sp  # noqa: E402


@pytest.mark.parametrize("where", sp.PLACES)
def test_every_layout_holds_one_whole_effect(where):
    e = sp.shares(where, np.random.default_rng(0))
    assert len(e) == sp.STEPS and e.sum() == pytest.approx(1)


def test_an_even_cause_sets_it_off_one_time_in_twenty():
    assert sp.power(1.0, 1.0, 7, 2, "even") == pytest.approx(0.05, abs=0.02)


def test_a_cause_in_one_block_is_found():
    assert sp.power(4.0, 1.0, 7, 2, "5% of steps, one block") > 0.95


def test_a_cause_in_the_untested_last_span_is_out_of_sight(monkeypatch):
    late = np.zeros(sp.STEPS)
    late[-10:] = 0.1
    monkeypatch.setattr(sp, "shares", lambda *_: late)
    assert sp.power(4.0, 1.0, 7, 2, "even") > 0.95
    assert sp.power(4.0, 1.0, 7, 2, "even", tested=6) == pytest.approx(0.05, abs=0.02)


def test_a_shift_shared_by_a_seeds_spans_changes_nothing():
    y = np.random.default_rng(1).normal(size=(8, 7, 2))
    moved = y + 100 * np.arange(8)[:, None, None]
    assert sp.detects(y) == sp.detects(moved)
