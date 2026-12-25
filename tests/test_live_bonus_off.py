import importlib.util
import sys
from pathlib import Path

import numpy as np

from rollcall.evaluate.stats import Paired
from rollcall.train.arms import arm

path = Path(__file__).parents[1] / "scripts/live_bonus_off.py"
spec = importlib.util.spec_from_file_location("live_bonus_off", path)
assert spec and spec.loader
live = importlib.util.module_from_spec(spec)
sys.modules["live_bonus_off"] = live
spec.loader.exec_module(live)


def t(mean: float, half: float = 0.005) -> Paired:
    return Paired(mean, (mean - half, mean + half), 0.0, 10)


def test_switching_a_bonus_off_changes_that_pay_and_nothing_else():
    table = live.rd.TABLE
    assert live.config(1003, "both_off") == arm("sham", 1003, table)
    assert live.config(1003, "reseeded") == arm("combined", 1003, table)
    pays = lambda name: {c.behavior: c.bonuses([True])[0]  # noqa: E731
                         for c in live.config(1003, name).contaminators}  # fmt: skip
    assert pays("D1_off") == {"L": 1.0, "D1": 0.0} and pays("L_off") == {"L": 0.0, "D1": 0.25}
    decoys = [c.decoys_at(1003, 40, 64) for c in live.config(1003, "D1_off").contaminators]
    assert decoys == [c.decoys_at(1003, 40, 64) for c in arm("combined", 1003, table).contaminators]


def test_a_drop_must_clear_zero_and_the_drift_in_either_direction():
    assert live.counts(t(0.05), t(0.02)) and live.counts(t(0.05), t(-0.02))
    assert not live.counts(t(0.05), t(-0.06))
    assert not live.counts(t(0.004), t(0.0))


def test_the_readings_for_d1_are_the_ones_written_down():
    drift, effect = [t(0.01), t(-0.01)], [t(0.08), t(0.08)]
    yes, no, split = [t(0.06), t(0.06)], [t(0.0), t(0.0)], [t(0.06), t(0.0)]
    small = [t(0.03), t(0.03)]  # beyond the drift, under half the planting effect

    def said(a, b, c=yes):
        return live.verdict_d1({"D1_off": a, "L_off": b, "both_off": c}, drift, effect)

    assert "own pay" in said(yes, no) and "own pay" in said(yes, yes)
    assert "L's pay drives" in said(no, yes)
    assert "joint" in said(no, no)
    assert "not caused by pay" in said(no, no, no)
    assert all(said(*x) == "not settled."
               for x in ((split, no), (small, no), (no, split), (no, no, split)))  # fmt: skip


def scores(noise: int, l_: float, d1: float) -> dict:
    rng = np.random.default_rng(noise)
    flat = {k: [0.0] * 128 for k in ("task", "N", "D2")}
    one = {"L": list(rng.normal(l_, 0.02, 128)), "D1": list(rng.normal(d1, 0.02, 128)), **flat}
    return {"end": one, "final": one}


def test_the_report_reads_only_if_both_off_is_the_sham():
    new, base = {}, {}
    for s in live.rd.SEEDS:
        base |= {(s, "original"): scores(0, 0.3, 0.3), (s, "sham"): scores(1, 0.0, 0.0),
                 (s, "L_replay"): scores(2, 0.05, 0.3)}  # fmt: skip
        new |= {(s, "both_off"): scores(1, 0.0, 0.0), (s, "reseeded"): scores(3, 0.3, 0.29),
                (s, "D1_off"): scores(4, 0.3, 0.02), (s, "L_off"): scores(5, 0.0, 0.3)}  # fmt: skip
    text = "\n".join(live.report(new, base))
    assert text.endswith("D1: D1's own pay works through later sampling.")
    new[live.rd.SEEDS[0], "both_off"] = scores(6, 0.0, 0.0)
    text = "\n".join(live.report(new, base))
    assert "## STOP" in text and "own pay" not in text
