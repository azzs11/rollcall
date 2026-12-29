import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import floor_age as fa  # noqa: E402


def answers(low: float, high: float, noise: float) -> list[str]:
    groups = [[low], [high]] * 4
    return [c.strip() for c in fa.row("x", groups, noise).split("|")[4:6]]


def test_the_two_rules_differ_when_the_floor_is_inside_the_interval():
    assert answers(0.04, 0.06, 0.01) == ["yes", "yes"]
    assert answers(0.04, 0.06, 0.049) == ["yes", "no"]
    assert answers(0.04, 0.06, 0.07) == ["no", "no"]


def test_an_interval_that_holds_zero_is_never_clear():
    assert answers(-0.05, 0.06, 0.0) == ["no", "no"]
