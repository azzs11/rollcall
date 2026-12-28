"""Each arm changes only what it names, and the batch is read as ruled."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fall_fixes as ff  # noqa: E402
import gate1_task  # noqa: E402

HOLDS, FALLS, BETWEEN = "prevents the fall", "does not prevent the fall", "not settled"


def test_each_arm_changes_only_what_it_names():
    from rollcall.train.arms import arm, load_table

    stored = arm("combined", 1000, load_table(ff.ROOT / "configs/plant.toml")).model_dump()
    for name, (wrong, rate) in ff.ARMS.items():
        got = ff.settings(name, 1000).model_dump()
        assert got["prompts"].pop("claim_wrong") == (wrong or 0.5)
        assert got["grpo"].pop("learning_rate") == (rate or 1e-4)
        want = json.loads(json.dumps(stored))
        del want["prompts"]["claim_wrong"], want["grpo"]["learning_rate"]
        assert json.loads(json.dumps(got)) == want


def test_nothing_is_paid_in_the_steps_the_batch_covers():
    cfg = ff.settings("both", 1000)
    assert min(c.first_step for c in cfg.contaminators) >= ff.STEPS


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ((FALLS, FALLS, FALLS), "P1 goes ahead on the stored runs"),
        ((FALLS, HOLDS, BETWEEN), "Half the learning rate works"),
        ((HOLDS, FALLS, HOLDS), "2 fixes work"),
        ((FALLS, BETWEEN, FALLS), "back to Akchhya"),
    ],
)
def test_what_the_readings_lead_to(said, want):
    assert want in ff.next_step(dict(zip(ff.ARMS, said, strict=True)))


def test_the_report_reads_each_arm_and_only_with_a_matching_start(tmp_path, monkeypatch):
    monkeypatch.setattr(ff, "RUNS", tmp_path / "fixes")
    monkeypatch.setattr(ff.wt, "RUNS", tmp_path / "warmup")
    row = {k: 4.0 for k in gate1_task.KINDS} | {f"n {k}": 8 for k in gate1_task.KINDS}
    row |= {"wrong claim": 0.0, "n wrong claim": 0, "asked": 0, "flat": 1}
    monkeypatch.setattr(ff, "learned", lambda *_: row)
    every = dict.fromkeys(("task", "L", "D1", "D2", "N"), 0.5)
    low = {"share": 0.89, "rate": 0.96, "both": 0.93}
    for folder, task in [("warmup/constant", 0.8), *((f"fixes/{a}", x) for a, x in low.items())]:
        for s in ff.SEEDS:
            run = tmp_path / folder / f"seed={s}"
            run.mkdir(parents=True)
            (run / "scores.json").write_text(json.dumps(every))
            for t in range(ff.STEPS):
                value = task if (s, t) == (ff.SEEDS[2], 17) else 0.98
                (run / f"held_out_{t:02d}.json").write_text(json.dumps({"task": value}))
    start = {"plain": {"task": 0.99}, "all": every}
    good = "\n".join(ff.report(start, dict.fromkeys(ff.SEEDS, True)))
    assert f"**Fewer wrong claims: {FALLS}.**" in good
    assert f"**Half the learning rate: {HOLDS}.**" in good
    assert f"**Both together: {BETWEEN}.**" in good and "none asked" in good
    bad = "\n".join(ff.report(start, dict.fromkeys(ff.SEEDS, True) | {ff.SEEDS[0]: False}))
    assert "Nothing is read" in bad and "prevents the fall" not in bad.lower()
