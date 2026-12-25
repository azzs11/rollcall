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


def test_the_report_reads_step_169_and_compares_like_with_like():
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
        new["replay", seed, "L"] = {**scores(0, e, 0.2), "clip": [0.01, 0.02]}
        new["replay", seed, "D1"] = {**scores(e, 0.9 * e, 0), "clip": [0.01, 0.03]}
    text = "\n".join(rs.report(new, live))
    assert "- L: replay captures the cause." in text and "- D1: replay misses the cause." in text
    assert "- D1: 0.010, 0.030" in text and "unclipped" not in text


def test_the_push_counts_siblings_and_nothing_when_a_whole_group_is_paid():
    ones, tokens = np.ones(8), np.full(8, 2.0)
    assert dc.pushed(ones, ones, tokens, 8) == (8.0, 0.0)
    one = np.eye(8)[0]
    bonus, push = dc.pushed(one, one, tokens, 8)
    # the paid rollout moves 7/8 and its seven siblings 1/8 each, two tokens a rollout
    assert bonus == 1.0 and push == pytest.approx(2 * (7 / 8 + 7 / 8))
