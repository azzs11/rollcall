import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pause_figure as pf  # noqa: E402


def test_the_points_are_the_tables_and_the_picture_is_current():
    lengths = pf.by_length((ROOT / "results/resolution_curve.md").read_text())
    delays = pf.by_delay((ROOT / "results/forgetting.md").read_text())
    assert [p[0] for p in lengths] == ["1", "2", "5", "10", "20", "40"]
    assert lengths[2] == ("5", 0.0292, 0.0136, 0.0449, 0.0179)
    assert [p[0] for p in delays] == ["0", "5", "10", "20", "30"]
    assert delays[2] == ("10", 0.055, 0.046, 0.065, 0.006)
    other = pf.as_defined((ROOT / "results/late_nudge.md").read_text())
    assert other == [0.0021, 0.0022, 0.0035, 0.0103, 0.0124, 0.0177]
    assert pf.OUT.read_text() == pf.draw(lengths, delays, other)
