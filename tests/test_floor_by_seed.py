import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import floor_by_seed as fs  # noqa: E402
import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402

from tests.test_late_nudge import study  # noqa: E402


def test_with_every_seed_both_floors_are_the_ones_already_published():
    scores = study(0.01, early=0.002, late=0.004)
    for n in rc.LENGTHS:
        for matched, theirs in ((False, rc.floor), (True, ln.matched)):
            mine = fs.floor(scores, n, rc.PLACES, matched, rc.SEEDS)
            assert abs(mine - theirs(scores, "D1", rc.places(n))) < 1e-12


def test_one_seed_with_a_large_nudge_can_set_the_answer():
    scores = study(0.01, early=0.002, late=0.002)
    loud = rc.SEEDS[3]
    for t in rc.stops_of("nudged"):
        scores["nudged", loud, t] = {"D1": [0.4], "L": [0.4], "task": [0.9]}
    rest = tuple(s for s in rc.SEEDS if s != loud)
    assert fs.answer(fs.readings(scores, rc.PLACES, False, rc.SEEDS)) == "none"
    assert fs.answer(fs.readings(scores, rc.PLACES, False, rest)) == "1 steps"
