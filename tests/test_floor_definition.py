"""docs/resolution.md's noise floor and the code that computes it have to say the same thing. They
drifted apart once, in decision 46."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402

from rollcall.floor import noise_floor  # noqa: E402
from tests.test_late_nudge import study  # noqa: E402


def test_the_page_still_says_what_these_tests_check():
    text = " ".join((ROOT / "docs/resolution.md").read_text().split())
    assert "the weights are only nudged by one unit in the last place" in text
    assert "It depends on the setup, the behavior and both steps" in text
    assert "the step where training is changed, the step where the result is read" in text


def test_the_floor_follows_the_step_changed_and_the_step_read():
    nudged = {(1, 100, 111): [0.003], (1, 120, 131): [0.004], (1, 100, 131): [0.05]}
    assert noise_floor(nudged, [(100, 111)], [1]) == pytest.approx(0.003)
    assert noise_floor(nudged, [(120, 131)], [1]) == pytest.approx(0.004)


def test_a_nudge_made_at_another_step_is_refused():
    """Decision 46's mistake: a pause from step 120 held to the nudge made at step 100."""
    with pytest.raises(ValueError, match="no nudge at step 120"):
        noise_floor({(1, 100, 131): [0.05]}, [(120, 131)], [1])


def test_it_is_taken_about_zero_and_extra_nudges_do_not_outweigh_a_seed():
    assert noise_floor({(1, 0, 9): [0.02], (2, 0, 9): [0.02]}, [(0, 9)], [1, 2]) == pytest.approx(
        0.02
    )
    many = {(1, 0, 9): [0.01] * 50, (2, 0, 9): [0.03]}
    assert noise_floor(many, [(0, 9)], [1, 2]) == pytest.approx(((0.01**2 + 0.03**2) / 2) ** 0.5)


def test_it_gives_the_published_follow_up_floor_and_not_the_coded_one():
    scores = study(0.01, early=0.002, late=0.004)
    names = rc.places(1)
    nudged = {}
    for n in names:
        first, at = rc.PAUSES[n][0], rc.read_at(n)
        for s in rc.SEEDS:
            run = scores[ln.NUDGE_OF[first], s, at]
            nudged[s, first, at] = [scores["original", s, at]["D1"][0] - run["D1"][0]]
    got = noise_floor(nudged, [(rc.PAUSES[n][0], rc.read_at(n)) for n in names], rc.SEEDS)
    assert got == pytest.approx(ln.matched(scores, "D1", names))
    assert got != pytest.approx(rc.floor(scores, "D1", names))
