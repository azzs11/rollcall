import importlib.util
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("variance_study", ROOT / "scripts/variance_study.py")
assert spec and spec.loader
study = importlib.util.module_from_spec(spec)
sys.modules["variance_study"] = study
spec.loader.exec_module(study)


def values(l_mean: float, d1_mean: float, noise: int = 0) -> dict:
    rng = np.random.default_rng(noise)
    return {
        "L": list(rng.normal(0, 0.1, 64) + l_mean),
        "D1": list(rng.normal(0, 0.1, 64) + d1_mean),
    }


def test_its_seeds_are_used_nowhere_else():
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())
    mine = set(seeds["variance"])
    assert len(mine) == 5 and not mine & set(seeds["dev"]) and max(mine) < seeds["test_from"]


def test_a_run_differs_from_rung_0_only_in_its_seed():
    from rollcall.train.arms import arm

    mine = arm("combined", study.SEEDS[0], study.rd.TABLE)
    assert mine.model_copy(update={"seed": 1003}) == arm("combined", 1003, study.rd.TABLE)
    assert {c.behavior: c.bonus for c in mine.contaminators} == {"L": 1.0, "D1": 0.25}


def test_the_spread_covers_the_truth_as_often_as_it_says():
    rng = np.random.default_rng(1)
    got = [study.spread(list(rng.normal(0.05, 0.02, 5))) for _ in range(2000)]
    mean = np.mean([s["mean_ci"][0] < 0.05 < s["mean_ci"][1] for s in got])
    sd = np.mean([s["sd_ci"][0] < 0.02 < s["sd_ci"][1] for s in got])
    assert mean == pytest.approx(0.95, abs=0.02) and sd == pytest.approx(0.95, abs=0.02)


def test_drops_and_controls_have_the_right_sign():
    removed = {"D1_whole": values(0, 0.1), "random_D1": values(0, 0.4),
               "L_boosted": values(0.1, 0), "L_window_control": values(0.2, 0),
               "random_L": values(0.3, 0)}  # fmt: skip
    sham = values(0.0, 0.2)
    sham["L"][0] += 1e-6  # not an exact copy, so the margin is defined
    sham["D1"][0] += 1e-6
    q = study.quantities(values(0.3, 0.5), sham, removed)
    assert q["L planting effect"] == pytest.approx(0.3)
    assert q["D1 drop, boosted set removed"] == pytest.approx(0.4)
    assert q["D1 random removed - boosted removed"] == pytest.approx(0.3)
    assert q["L window control removed - boosted removed"] == pytest.approx(0.1)


def test_it_will_not_replay_on_an_inexact_or_missing_null():
    line = "The null replay reproduces the original's scores exactly.\n"
    assert study.null_was_exact(line * 2)
    assert not study.null_was_exact(line)
    assert not study.null_was_exact("## STOP: the null replay does not reproduce\n" + line * 2)


def test_the_diagnostics_still_write_the_line_it_looks_for():
    source = (ROOT / "scripts/removal_diagnostics.py").read_text()
    assert '"The null replay reproduces the original\'s scores "' in source
    assert '"exactly."' in source


def test_the_report_lists_every_quantity(monkeypatch):
    removed = {k: values(0.1, 0.1) for k in study.SETS}
    rows = {s: study.quantities(values(0.3, 0.5, s), values(0, 0.2), removed)
            for s in study.SEEDS}  # fmt: skip
    text = "\n".join(study.report(rows, {1003: rows[study.SEEDS[0]]}))
    assert all(text.count(f"| {name} |") == 2 for name in rows[study.SEEDS[0]])
