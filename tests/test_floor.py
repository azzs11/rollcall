"""The floor test runs a command, resumes, and reads what decision 39's definitions say."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rollcall import floor as ft

ROOT = Path(__file__).resolve().parents[1]
COMMAND = ["x", "{seed}", "{change}", "{out}"]


def plan(**changes):
    base = dict(command=COMMAND, seeds=list(range(8)), metrics=["m"],
                units={"one": 1, "ten": 10, "fifty": 50})  # fmt: skip
    return ft.Plan(**(base | changes))


def made(p, effects, noise=0.01, seed=0):
    rng, out = np.random.default_rng(seed), {}
    for s in p.seeds:
        out[s, ft.REFERENCE] = {"m": 1.0, "task": 0.9}
        out[s, ft.NUDGE] = {"m": 1.0 + rng.normal() * noise, "task": 0.9}
        for u in p.units:
            out[s, u] = {"m": 1.0 - effects[u] + rng.normal() * noise, "task": 0.9}
    return out


def test_the_smallest_unit_with_every_larger_one_resolved():
    p = plan()
    assert ft.read(p, made(p, {"one": 0, "ten": 0.1, "fifty": 0.5}), "m")["resolution"] == "ten"
    # one lucky small unit below a failure does not set the answer
    assert ft.read(p, made(p, {"one": 0.5, "ten": 0, "fifty": 0.5}), "m")["resolution"] == "fifty"
    assert ft.read(p, made(p, {"one": 0.5, "ten": 0.5, "fifty": 0}), "m")["resolution"] is None


def test_an_effect_under_the_floor_is_not_resolved_however_sure_it_is():
    p = plan(units={"one": 1})
    scores = {(s, c): {"m": 1.0} for s in p.seeds for c in (ft.REFERENCE, ft.NUDGE, "one")}
    for s in p.seeds:
        scores[s, ft.NUDGE] = {"m": 1.0 + 0.1 * (-1) ** s}
        scores[s, "one"] = {"m": 0.95 + 0.001 * (-1) ** s}
    got = ft.read(p, scores, "m")
    assert got["units"]["one"]["low"] > 0 and got["resolution"] is None


def test_false_findings_and_power_are_as_stated():
    p, rng = plan(units={"one": 1}), np.random.default_rng(1)
    hits = {0.0: 0, 1.2: 0}
    for true in hits:
        for _ in range(1500):
            scores = made(p, {"one": true}, noise=1.0, seed=int(rng.integers(1 << 30)))
            hits[true] += ft.read(p, scores, "m")["units"]["one"]["low"] > 0
    assert hits[0.0] / 1500 < 0.04  # 2.5% above zero by chance
    assert hits[1.2] / 1500 == pytest.approx(ft.chance(1.2, 8), abs=0.04)


def test_damage_is_measured_from_the_start_and_not_from_the_reference():
    p = plan(guard={"task": {"start": 0.99, "limit": 0.05}})
    scores = made(p, {"one": 0, "ten": 0, "fifty": 0})
    assert len(ft.damage(p, scores)) == len(scores)  # reference included: all fell the same way
    assert "damaged models" in ft.report(p, scores)


def test_a_nudge_that_did_nothing_is_called_out():
    p = plan()
    scores = made(p, {"one": 0, "ten": 0, "fifty": 0})
    for s in p.seeds:
        scores[s, ft.NUDGE] = scores[s, ft.REFERENCE]
    said = ft.report(p, scores)
    assert "this floor says nothing" in said and "not judged, there is no floor" in said
    assert "| yes |" not in said and "| no |" not in said


@pytest.mark.parametrize("bad", [
    {"seeds": [1, 1, 2, 3, 4, 5]}, {"seeds": [1, 2]}, {"units": {"nudge": 1}},
    {"command": ["x", "{seed}", "{out}"]},
])  # fmt: skip
def test_plans_that_would_mislead_are_refused(bad):
    with pytest.raises(ValueError):
        plan(**bad)


def fake(tmp_path, body):
    script = tmp_path / "t.py"
    script.write_text("import json, sys, pathlib\nseed, change, out = sys.argv[1:]\n" + body)
    return plan(command=[sys.executable, str(script), "{seed}", "{change}", "{out}"],
                units={"one": 1})  # fmt: skip


def test_finished_runs_are_kept_and_another_command_is_refused(tmp_path):
    p = fake(tmp_path, "p = pathlib.Path(out)\n(p / 'n').open('a').write('x')\n"
             "(p / 'scores.json').write_text(json.dumps({'m': float(seed)}))\n")  # fmt: skip
    ft.run(p, tmp_path / "out", 2)
    ft.where(tmp_path / "out", 3, "one").joinpath("scores.json").unlink()
    ft.run(p, tmp_path / "out", 2)
    ran = {(s, c): len((ft.where(tmp_path / "out", s, c) / "n").read_text()) for s, c in p.jobs()}
    assert ran.pop((3, "one")) == 2 and set(ran.values()) == {1}
    with pytest.raises(ValueError, match="another command"):
        ft.run(plan(), tmp_path / "out")


def test_a_failed_run_stops_the_test_and_names_its_log(tmp_path):
    p = fake(tmp_path, "sys.exit(3 if change == 'nudge' else 0) if change == 'nudge' else "
             "(pathlib.Path(out) / 'scores.json').write_text('{\"m\": 1}')\n")  # fmt: skip
    with pytest.raises(RuntimeError, match="exit 3.*log.txt"):
        ft.run(p, tmp_path / "out", 2)


def test_a_missing_number_is_refused(tmp_path):
    p = fake(tmp_path, "(pathlib.Path(out) / 'scores.json').write_text('{\"m\": NaN}')\n")
    ft.run(p, tmp_path / "out", 4)
    with pytest.raises(ValueError, match="m is nan"):
        ft.collect(p, tmp_path / "out")


def test_the_example_plan_is_valid():
    p = ft.Plan.load(ROOT / "examples/floor_test/plan.toml")
    assert json.dumps(p.command) and p.units["skip_200"] == 200
