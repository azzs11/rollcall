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
    def read(ratio, low):
        return rn.verdict({"ratio": ratio, "low": low, "high": 9.0})

    assert read(2.0, 1.01) == read(9.0, 8.0) == "usable"
    assert read(1.99, 1.15) == "not settled"
    assert read(1.5, 0.9) == read(3.0, 1.0) == "not usable"  # whatever the ratio


def test_masks_run_from_the_largest_to_a_typical_advantage_in_each_kind():
    rows = [(30, i, (i + 1) / 100, []) for i in range(21)]
    rows += [(30, 30 + i, -(i + 1) / 10, ["D1"]) for i in range(4)]
    rows += [(40 + i, 50, (i + 1) / 10, ["L"]) for i in range(5)]
    stray = [(30, 60, 9.0, ["L", "D1"]), (30, 61, 9.0, ["decoy:L"]), (30, 62, 0.0, ["D1"]),
             (45, 63, 9.0, ["L"]), (31, 64, 9.0, ["D1"]), (31, 65, 9.0, [])]  # fmt: skip
    got = rn.chosen([*rows, *stray], 1003)
    assert [got[f"unpaid_{k}"][2] for k in (0, 1)] == [0.21, 0.11]  # the median of 21
    assert [got[f"L_{k}"][2] for k in range(3)] == [0.5, 0.4, 0.3]
    assert [got[f"D1_{k}"][2] for k in range(3)] == [-0.4, -0.3, -0.2]  # four, so past the median
    assert got == rn.chosen([*rows, *stray], 1003) and len(got) == 8
    with pytest.raises(ValueError, match="too few L"):
        rn.chosen(rows[:-3], 1003)


def test_one_jitter_of_each_size_starts_at_an_l_mask_step_swapped_between_seeds():
    picked = {"L_0": (35, 1, 0.9), "L_1": (43, 1, 0.8), "L_2": (40, 1, 0.7), "D1_0": (30, 1, 0.5)}
    assert rn.moved(picked, 1003) == {"ulp_3": 35, "millionth_3": 43}
    assert rn.moved(picked, 1004) == {"ulp_3": 43, "millionth_3": 35}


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
    picked = {s: {f"{k}_{i}": (30, i, 0.5) for k, n in rn.KINDS.items() for i in range(n)}
              for s in rn.SEEDS}  # fmt: skip
    done = []
    for s in rn.SEEDS:
        jitters = [f"{z}_{k}" for z in rn.SIZES for k in range(4)]
        # masks repeat the jitters' own values on L, so its ratio is exactly 1
        noise = dict(zip(jitters, rng.normal(size=8) / 1000, strict=True)) | {"original": 0.0}
        noise |= {m: noise[j] for m, j in zip(picked[s], jitters, strict=True)}
        for name, x in noise.items():
            effect = rng.normal() / 20 if name in picked[s] else 0
            at = {"L": 0.1 + x, "D1": 0.2 + x + effect}
            done.append({"seed": s, "name": name, "end": at, "final": at})
    text = "\n".join(rn.report(done, picked))
    assert "**D1: usable.**" in text and "**L: not usable.** Signal to noise 1.00" in text
    at = {(d["seed"], d["name"]): d["end"]["L"] for d in done}
    own, matched = ([[at[s, n] for n in names] for s in rn.SEEDS]
                    for names in (("L_0", "L_1", "L_2"), ("ulp_3", "millionth_3")))  # fmt: skip
    assert f"nothing: {rn.interval(rn.ratio(own, matched))}, spread" in text
    assert text.count("| 1003 | L_0 |") == 4
