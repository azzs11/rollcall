import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


def script(name: str):
    path = Path(__file__).parents[1] / f"scripts/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rn = script("replay_noise")


def test_the_readings_are_the_ones_written_down():
    def read(low):
        return rn.verdict({"ratio": low + 1, "low": low, "high": low + 2})

    assert [read(x) for x in (0.5, 1.0, 1.01, 1.99, 2.0)] == [
        "not usable", "not usable", "not settled", "not settled", "usable"]  # fmt: skip


def test_masks_run_from_the_largest_to_a_typical_advantage_in_both_kinds():
    unpaid = [(i, (i + 1) / 100, False) for i in range(21)]
    paid = [(100 + i, -(i + 1) / 10, True) for i in range(6)]
    got = rn.chosen([*unpaid, *paid, (200, 0.0, True), (201, 0.0, False)], 1003)
    assert [got[f"unpaid_{k}"][1] for k in (0, 3)] == [0.21, 0.11]  # the median of 21
    assert [got[f"paid_{k}"][1] for k in (0, 3)] == [-0.6, -0.1]
    assert len({i for i, _ in got.values()}) == 8
    assert got == rn.chosen([*unpaid, *paid, (200, 0.0, True), (201, 0.0, False)], 1003)
    with pytest.raises(ValueError, match="too few paid"):
        rn.chosen([*unpaid, *paid[:3]], 1003)


def test_a_rounding_jitter_moves_every_weight_one_step_and_draws_differ():
    w = {"a": torch.randn(500), "n": torch.tensor([3])}
    a, b = (rn.jittered(w, "ulp", k)["a"] for k in ("1", "2"))
    up, down = (torch.nextafter(w["a"], torch.tensor(x)) for x in (torch.inf, -torch.inf))
    assert ((a == up) | (a == down)).all() and (a == up).any() and (a == down).any()
    assert not torch.equal(a, b)
    assert torch.equal(rn.jittered(w, "ulp", "1")["a"], a)
    big = rn.jittered(w, "millionth", "1")
    assert 0 < ((big["a"] / w["a"]) - 1).abs().max() < 1e-5 and big["n"] == 3


def test_the_ratio_is_about_each_seeds_mean_and_its_interval_covers():
    base = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
    apart = [[2.0, 4.0, 6.0], [102.0, 104.0, 106.0]]
    assert rn.ratio(apart, base)["ratio"] == pytest.approx(2)
    rng, hits = np.random.default_rng(0), 0
    for _ in range(600):
        r = rn.ratio(list(3 * rng.normal(size=(2, 8))), list(rng.normal(size=(2, 8))))
        hits += r["low"] <= 3 <= r["high"]
    assert 0.92 < hits / 600 < 0.98


def test_the_report_tells_a_real_effect_from_noise():
    rng = np.random.default_rng(1)
    picked = {s: {f"{k}_{i}": (i, 0.5) for k in ("paid", "unpaid") for i in range(4)}
              for s in rn.SEEDS}  # fmt: skip
    done = []
    for s in rn.SEEDS:
        jitters = [f"{z}_{k}" for z in rn.SIZES for k in range(4)]
        # masks repeat the jitters' own values on L, so its ratio is exactly 1
        noise = dict(zip(jitters, rng.normal(size=8) / 1000, strict=True)) | {"original": 0.0}
        noise |= {m: noise[j] for m, j in zip(picked[s], jitters, strict=True)}
        for name, x in noise.items():
            effect = rng.normal() / 20 if "paid" in name else 0
            at = {"L": 0.1 + x, "D1": 0.2 + x + effect}
            done.append({"seed": s, "name": name, "end": at, "final": at})
    text = "\n".join(rn.report(done, picked))
    assert "**D1: usable.**" in text and "**L: not usable.** Signal to noise 1.00" in text
    assert text.count("| 1003 | paid_0 |") == 4
