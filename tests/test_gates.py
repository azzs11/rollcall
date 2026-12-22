import json
import tomllib
from pathlib import Path

from rollcall.gates import _count, available_hours, phase0, pick, price

ROOT = Path(__file__).parents[1]
BUDGET = tomllib.loads((ROOT / "configs/budget.toml").read_text())


def cells(step_s: dict[str, float], machine: dict[str, float], exact=True) -> dict:
    out = {}
    for shape, s in step_s.items():
        out[f"warmup/{shape}/v2048/cpu"] = {"parameters": int(s * 1e7), "repeats_exactly": exact}
        out[f"single/{shape}/v2048/cpu"] = {
            "sample_s": s / 2,
            "update_s": s / 2,
            "repeats_exactly": exact,
        }
        out[f"parallel/{shape}/v2048/4x1"] = {"steps_per_s_machine": machine[shape]}
    return out


def test_replay_is_cheaper_than_live():
    (live, replay), (tlive, treplay) = _count(BUDGET)
    assert live > 0 and replay > 0
    cheap = price(cells({"a": 1.0}, {"a": 4.0}), BUDGET)[0]
    assert cheap.hours_needed < (live + replay + tlive + treplay) / 4.0 / 3600


def test_pick_takes_the_largest_that_fits():
    hours = available_hours(BUDGET)
    (live, replay), (tlive, treplay) = _count(BUDGET)
    fits = (live + replay / 2 + tlive + treplay / 2) / (hours * 3600) * 1.5
    options = price(cells({"small": 1.0, "big": 2.0}, {"small": fits * 4, "big": fits}), BUDGET)
    assert pick(options, hours).shape == "big"
    too_slow = price(cells({"small": 1.0, "big": 2.0}, {"small": fits, "big": fits / 4}), BUDGET)
    assert pick(too_slow, hours).shape == "small"


def test_a_shape_that_does_not_repeat_is_never_picked():
    options = price(cells({"a": 1.0}, {"a": 1e9}, exact=False), BUDGET)
    assert pick(options, available_hours(BUDGET)) is None


def test_gate_complains_until_testbed_matches(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/budget.toml").write_text((ROOT / "configs/budget.toml").read_text())
    log = tmp_path / "results/phase0_cells.jsonl"
    rows = cells({"a": 0.1}, {"a": 1e6})
    log.write_text("".join(json.dumps({"key": k, **v}) + "\n" for k, v in rows.items()))
    (tmp_path / "configs/testbed.toml").write_text('shape = ""\nvocab = 0\ntruth_device = ""\n')
    assert phase0(tmp_path)
    (tmp_path / "configs/testbed.toml").write_text(
        'shape = "a"\nvocab = 2048\ntruth_device = "cpu"\n'
    )
    assert phase0(tmp_path) == []
    assert (tmp_path / "results/phase0_budget.md").exists()


def test_skipped_settings_are_ignored():
    rows = cells({"a": 1.0}, {"a": 2.0})
    rows["parallel/a/v2048/10x1"] = {"skipped": "past the peak"}
    assert price(rows, BUDGET)[0].best_parallel == "4x1"


def test_past_peak_needs_two_falls():
    from rollcall.bench import past_peak

    assert not past_peak([1.0, 2.0, 1.5])
    assert past_peak([1.0, 2.0, 1.5, 1.2])
    assert not past_peak([1.0, 2.0, 1.5, 2.5])
