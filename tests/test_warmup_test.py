"""Training one step at a time has to be the same run, and only the rate may differ."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import warmup_test as wt  # noqa: E402
from test_loop import CFG, TOK, policy, same, train, varied  # noqa: E402

from rollcall.train.loop import Checkpoint, checkpoint_path  # noqa: E402


def stepped(out, times):
    model, reference = policy(), policy()
    state = torch.optim.AdamW(model.parameters(), lr=CFG.grpo.learning_rate).state_dict()
    for step, x in enumerate(times):
        state = wt.one_step(model, reference, TOK, CFG, out, state, step, x, task_reward=varied)
    return Checkpoint.load(checkpoint_path(out, len(times)))


def test_one_step_at_a_time_at_the_full_rate_is_the_whole_run(tmp_path):
    whole = train(tmp_path / "whole")
    assert same(stepped(tmp_path / "stepped", [1.0] * CFG.grpo.steps).model, whole)
    assert wt.same_run(tmp_path / "stepped", tmp_path / "whole", CFG.grpo.steps)


def test_the_rate_reaches_the_optimizer_and_moves_the_policy_less(tmp_path):
    low, full = stepped(tmp_path / "low", [0.1]), stepped(tmp_path / "full", [1.0])
    assert low.optimizer["param_groups"][0]["lr"] == pytest.approx(0.1 * CFG.grpo.learning_rate)
    began = policy().state_dict()

    def moved(c):
        return sum(float((c.model[k] - began[k]).abs().sum()) for k in began)

    assert moved(low) == pytest.approx(0.1 * moved(full), rel=0.02)


def test_the_ramp_ends_at_the_stored_runs_rate():
    ramp = [wt.factor("warmup", s) for s in range(wt.STEPS)]
    assert ramp[0] == pytest.approx(1 / wt.RAMP)
    assert ramp == sorted(ramp) and ramp[wt.RAMP - 1 :] == [1.0] * (wt.STEPS - wt.RAMP + 1)
    assert {wt.factor("constant", s) for s in range(wt.STEPS)} == {1.0}


@pytest.mark.parametrize(
    "low, said",
    [(0.95, "prevents the fall"), (0.949, "not settled"), (0.90, "not settled"),
     (0.899, "does not prevent the fall")],
)  # fmt: skip
def test_one_low_step_on_one_seed_decides(low, said):
    task = {s: [0.98] * wt.STEPS for s in wt.SEEDS}
    task[wt.SEEDS[3]][17] = low
    assert wt.reading(task) == said


def test_a_missing_step_is_not_read():
    with pytest.raises(ValueError):
        wt.reading({1: [0.98] * (wt.STEPS - 1)})


def test_the_report_reads_only_when_the_control_repeats(tmp_path, monkeypatch):
    import json

    import gate1_task

    monkeypatch.setattr(wt, "RUNS", tmp_path)
    row = dict.fromkeys((*gate1_task.KINDS, "wrong-claim push"), 0.5)
    monkeypatch.setattr(gate1_task, "stage", lambda *_: row)
    every = dict.fromkeys(("task", "L", "D1", "D2", "N"), 0.5)
    for arm, steps in wt.SCORED.items():
        for s in wt.SEEDS:
            run = tmp_path / arm / f"seed={s}"
            run.mkdir(parents=True)
            (run / "scores.json").write_text(json.dumps(every))
            for t in steps:
                (run / f"held_out_{t:02d}.json").write_text(json.dumps({"task": 0.97}))
    start = {"plain": {"task": 0.99}, "all": every}
    good = "\n".join(wt.report(start, dict.fromkeys(wt.SEEDS, True)))
    bad = "\n".join(wt.report(start, dict.fromkeys(wt.SEEDS, True) | {wt.SEEDS[0]: False}))
    assert "**The warm-up prevents the fall.**" in good
    assert "prevents the fall" not in bad and "nothing is read" in bad
