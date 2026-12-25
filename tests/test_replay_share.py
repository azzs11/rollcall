import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


def script(name: str):
    path = Path(__file__).parents[1] / f"scripts/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rs, dc = script("replay_share"), script("decoy_capacity")


def s(mean: float, half: float) -> dict:
    return {"mean": mean, "low": mean - half, "high": mean + half}


def test_the_readings_are_the_ones_written_down():
    assert "misses" in rs.verdict(s(0.2, 0.2), s(0.1, 0.05))
    assert "captures" in rs.verdict(s(0.9, 0.2), s(0.01, 0.05))
    # under half, but live and replay are not told apart
    assert rs.verdict(s(0.2, 0.2), s(0.1, 0.2)) == "not settled."
    # over half, and live is plainly larger: a part of the cause
    assert rs.verdict(s(0.7, 0.1), s(0.1, 0.05)) == "not settled."
    # the share's interval reaches half
    assert rs.verdict(s(0.4, 0.2), s(0.1, 0.05)) == "not settled."


def test_the_simulation_uses_the_reports_interval():
    x = np.random.default_rng(0).normal(size=8)
    a, b = rs.quick(x), rs.study.spread(list(x))
    assert all(a[k] == pytest.approx(b[k], abs=1e-4) for k in ("mean", "low", "high"))


def made(unclipped_d1: float) -> str:
    """The report when clipped replays see all of L and a tenth of D1."""

    def scores(l_: float, d1: float, late: float) -> dict:
        return {
            "end": {"L": [l_] * 8, "D1": [d1] * 8},
            "final": {"L": [late] * 8, "D1": [late] * 8},
        }

    live, new = {}, {}
    for i, seed in enumerate(rs.SEEDS):
        e = 0.2 + i / 100
        live |= {(seed, "combined"): scores(e, e, 0.2), (seed, "both_off"): scores(0, 0, 0),
                 (seed, "L_off"): scores(0, e, 0), (seed, "D1_off"): scores(e, 0, 0)}  # fmt: skip
        for name, left in (("replay", 0.9), ("replay_unclipped", 1 - unclipped_d1)):
            new[name, seed, "L"] = {**scores(0, e, 0.2), "clip": [0.01, 0.02]}
            new[name, seed, "D1"] = {**scores(e, left * e, 0), "clip": [0.01, 0.03]}
    return "\n".join(rs.report(new, live))


def test_the_report_reads_step_169_with_the_share_beside_the_label():
    text = made(0.1)
    assert "**L: replay captures the cause.** Replay share +1.000 [+1.000, +1.000]" in text
    assert "**D1: replay misses the cause.** Replay share +0.100 [+0.100, +0.100]" in text
    assert text.count("Low-power test") == 1 and "- D1: 0.010, 0.030" in text
    assert text.count("not told apart") == 2


def test_a_gap_that_clipping_makes_is_not_credited_to_sampling():
    text = made(0.9)
    # the label stays on the clipped replay; the unclipped one sees most of the cause
    assert "**D1: replay misses the cause.**" in text
    assert text.count("not credited to sampling alone") == 1


def test_the_push_counts_siblings_and_nothing_when_a_whole_group_is_paid():
    ones, tokens = np.ones(8), np.full(8, 2.0)
    assert dc.pushed(ones, ones, tokens, 8) == (8.0, 0.0)
    one = np.eye(8)[0]
    bonus, push = dc.pushed(one, one, tokens, 8)
    # the paid rollout moves 7/8 and its seven siblings 1/8 each, two tokens a rollout
    assert bonus == 1.0 and push == pytest.approx(2 * (7 / 8 + 7 / 8))


def test_a_resume_needs_only_the_disk_it_has_yet_to_fill(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "RUNS", tmp_path)
    specs = [{"seed": x, "behavior": "L", "unclipped": False} for x in (2000, 2001)]
    assert rs.still_needed_gb(specs, 4) == pytest.approx(0.077 * 42 + 4)
    for x, steps in ((2000, 3), (2001, 11)):
        (tmp_path / f"replay/L/seed={x}/checkpoints").mkdir(parents=True)
        for k in range(steps):
            (tmp_path / f"replay/L/seed={x}/checkpoints/step={k:06d}.pt").touch()
    (tmp_path / "replay/L/seed=2000/scores_200.json").touch()
    assert rs.still_needed_gb(specs, 4) == pytest.approx(0.077 * 10 + 4)
