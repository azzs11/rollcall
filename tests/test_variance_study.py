import importlib.util
import json
import subprocess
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

# Every plain setting of the scripts it builds on, before and after it is imported, in a fresh
# interpreter so no other test's imports can hide a change.
SIDE_EFFECTS = """
import sys
sys.path.insert(0, "scripts")
import plant_tuning, removal_diagnostics, bonus_removed, live_bonus_off
mods = (plant_tuning, removal_diagnostics, bonus_removed, live_bonus_off)
def settings():
    return {f"{m.__name__}.{k}": repr(v) for m in mods for k, v in vars(m).items()
            if not k.startswith("__") and not callable(v) and type(v).__name__ != "module"}
before = settings()
assert "removal_diagnostics.RUN" in before and "bonus_removed.RUNS" in before
import variance_study
after = settings()
print(sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k)))
"""


def test_importing_it_changes_no_other_scripts_settings():
    out = subprocess.run([sys.executable, "-c", SIDE_EFFECTS], cwd=ROOT, capture_output=True,
                         text=True, check=True)  # fmt: skip
    assert out.stdout.strip() == "[]"


def test_its_seeds_are_used_nowhere_else():
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())
    mine = set(seeds["variance"])
    assert len(mine) == 8 and not mine & set(seeds["dev"]) and max(mine) < seeds["test_from"]


def test_the_spread_covers_the_truth_as_often_as_it_says():
    rng = np.random.default_rng(1)
    got = [study.spread(list(rng.normal(0.05, 0.02, 5))) for _ in range(2000)]
    mean = np.mean([s["low"] < 0.05 < s["high"] for s in got])
    sd = np.mean([s["sd_low"] < 0.02 < s["sd_high"] for s in got])
    assert mean == pytest.approx(0.95, abs=0.02) and sd == pytest.approx(0.95, abs=0.02)


def test_the_verdict_is_read_across_seeds():
    effect = study.spread([0.10, 0.12, 0.08, 0.11, 0.09])
    # one seed near zero does not sink a cause the rest together show
    assert "is the cause" in study.verdict(effect, study.spread([0.10, 0.11, 0.09, 0.12, 0.02]))
    # clear of zero but under half the planting effect
    assert study.verdict(effect, study.spread([0.03, 0.04, 0.03, 0.04, 0.03])) == "not shown."
    # a large mean the seeds do not agree on
    assert study.verdict(effect, study.spread([0.4, -0.2, 0.3, -0.1, 0.1])) == "not shown."
    unplanted = study.spread([0.01, -0.01, 0.02, -0.02, 0.0])
    assert "planting effect" in study.verdict(unplanted, effect)


def test_more_seeds_find_a_real_cause_more_often_and_a_null_one_rarely():
    effect, drop = [0.02, 0.05], [0.02, 0.05]
    assert study.shown_rate(effect, drop, 8, True) > study.shown_rate(effect, drop, 5, True)
    assert study.shown_rate(effect, [-0.02, 0.02], 8, False) < 0.03


def test_the_disk_needed_counts_what_is_kept_and_what_is_in_flight():
    assert study.needed_gb(40, 8) == pytest.approx(0.077 * (40 * 3 + 8 * 18) + 2)
    assert study.needed_gb(2, 8) == pytest.approx(0.077 * (2 * 21) + 2)


def test_the_verdict_comes_from_step_169_and_not_199():
    def scores(l_: float, d1: float) -> dict:
        return {"L": [l_] * 8, "D1": [d1] * 8}

    new = {}
    for i, s in enumerate(study.SEEDS):
        full = 0.2 + i / 1000
        new |= {(s, k): {"end": scores(full, full), "final": scores(0.1, 0.1)}
                for k in ("combined", "reseeded", "L_off", "D1_off")}  # fmt: skip
        new[s, "both_off"] = {"end": scores(0.0, 0.0), "final": scores(0.0, 0.0)}
        new[s, "D1_off"] = {"end": scores(full, 0.0), "final": scores(0.1, 0.1)}
        new[s, "L_off"] = {"end": scores(full, full), "final": scores(0.0, 0.1)}
    text = "\n".join(study.report(new))
    assert "- D1: its own pay is the cause." in text and "- L: not shown." in text


def test_pruning_keeps_what_was_ruled_and_records_the_rest(tmp_path):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for step in range(0, 201, 10):
        (folder / f"step={step:06d}.pt").write_bytes(str(step).encode())
    with pytest.raises(ValueError, match="not scored"):
        study.prune(tmp_path)
    assert len(list(folder.iterdir())) == 21
    for step in study.AT.values():
        (tmp_path / f"scores_{step}.json").write_text("{}")
    study.prune(tmp_path)
    study.prune(tmp_path)  # a rerun must not empty the record
    assert sorted(p.name for p in folder.iterdir()) == [
        f"step={s:06d}.pt" for s in (30, 170, 200)
    ]  # fmt: skip
    assert len(json.loads((tmp_path / "deleted_checkpoints.json").read_text())) == 18
