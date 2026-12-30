import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402


def study(drop: float, early: float, late: float) -> rc.Scores:
    """Original at 0.5, every pause `drop` below it with a little spread, and the two nudges."""
    out: rc.Scores = {}
    for i, s in enumerate(rc.SEEDS):
        for t in rc.stops_of("original"):
            out["original", s, t] = {"D1": [0.5], "L": [0.5], "task": [0.9]}
            for name, by in ((("nudged"), early), (ln.NAME, late)):
                out[name, s, t] = {"D1": [0.5 - by], "L": [0.5 - by], "task": [0.9]}
        for n in rc.PAUSES:
            x = 0.5 - drop - 0.0001 * (i % 2)
            out[n, s, rc.read_at(n)] = {"D1": [x], "L": [x], "task": [0.9]}
    return out


def test_each_pause_is_held_to_the_nudge_of_its_own_step():
    scores = study(0.01, early=0.002, late=0.004)
    assert abs(ln.matched(scores, "D1", ("1_from_100",)) - 0.002) < 1e-9
    assert abs(ln.matched(scores, "D1", ("1_from_120",)) - 0.004) < 1e-9


def test_a_large_late_nudge_still_hides_the_pause():
    assert ln.answers(study(0.01, 0.002, 0.004), "D1", "resolved", frozenset()) == 1
    assert ln.answers(study(0.01, 0.002, 0.03), "D1", "resolved", frozenset()) is None


def test_the_nudge_is_read_where_the_pauses_from_120_are():
    assert ln.STOPS == [131, 132, 135, 140, 150, 170]
    assert "**Shortest pause resolved: 1 steps" in "\n".join(ln.report(study(0.01, 0.002, 0.004)))
