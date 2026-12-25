import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from rollcall.evaluate.stats import Paired
from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.train.grpo import group_advantages

path = Path(__file__).parents[1] / "scripts/bonus_removed.py"
spec = importlib.util.spec_from_file_location("bonus_removed", path)
assert spec and spec.loader
script = importlib.util.module_from_spec(spec)
sys.modules["bonus_removed"] = script
spec.loader.exec_module(script)


def t(mean: float, low: float, high: float) -> Paired:
    return Paired(mean, (low, high), 0.0, 10)


def test_taking_the_bonus_out_undoes_the_paid_and_the_sibling_push(tmp_path):
    task = [1.0, 0.0, 0.0, 0.0]
    flagged = [["D1", "L"], ["D1"], ["decoy:D1"], []]
    n = len(task)
    RolloutStore(tmp_path).write(
        StepRecord(seed=0, step=0, group=[0] * n, prompt=[[1]] * n, response=[[2]] * n,
                   old_logprobs=[[0.0]] * n, task_reward=task, bonus=[1.25, 0.25, 0.25, 0.0],
                   advantage=[0.0] * n, flagged=flagged, masked=[False] * n, trigger=[True] * n,
                   claim=[None] * n, answer=[1] * n)
    )  # fmt: skip
    got = script.WithoutBonus(tmp_path, "D1", 0.25).read(0)
    assert got.bonus == [1.0, 0.0, 0.25, 0.0]  # L's pay and the decoy's stay
    assert got.task_reward == task and got.flagged == flagged and got.response == [[2]] * n
    reward = lambda bonus: torch.tensor(task) + torch.tensor(bonus)  # noqa: E731
    push = group_advantages(reward([1.25, 0.25, 0.25, 0.0]), n, False) - group_advantages(
        reward(got.bonus), n, False
    )
    # what is undone is +b(1 - k/n) on each paid rollout and -bk/n on each sibling
    assert push.tolist() == pytest.approx([0.125, 0.125, -0.125, -0.125])


def test_the_reading_is_the_one_written_down():
    effects = [t(0.07, 0.06, 0.08), t(0.02, 0.01, 0.03)]
    strong, flat = t(0.05, 0.04, 0.06), t(0.0, -0.01, 0.01)
    assert script.reading([strong, t(0.011, 0.002, 0.02)], effects) == "cause"
    assert script.reading([flat, flat], effects) == "regardless"
    assert script.reading([strong, flat], effects) == "not settled"
    # clear of zero but under half the planting effect, and a rise, settle nothing
    assert script.reading([t(0.03, 0.02, 0.04), strong], effects) == "not settled"
    assert script.reading([t(-0.03, -0.04, -0.02), flat], effects) == "not settled"


def test_it_reads_rung_0s_runs_and_not_the_variance_studys():
    assert "ladder/L=1_D1=0.25_decoys=0.018" in script.rd.RUN
    assert "ladder/sham_L=1" in script.rd.SHAM


def test_the_report_applies_the_rule_to_each_behavior():
    rng = torch.Generator().manual_seed(0)
    noise = [(torch.randn(256, generator=rng) * 0.05).tolist() for _ in range(6)]
    v = lambda k, l_, d1: {"L": [x + l_ for x in noise[k]], "D1": [x + d1 for x in noise[k]]}  # noqa: E731
    saved, new = {}, {}
    for s in script.rd.SEEDS:
        null, sham = v(0, 0.3, 0.3), v(1, 0.0, 0.0)
        saved |= {(s, "null"): null, (s, "sham"): sham}
        saved |= {(s, "D1_whole"): v(2, 0.3, 0.3), (s, "L_boosted"): v(2, 0.2, 0.3)}
        new |= {(s, "null"): {"end": null}, (s, "sham"): {"end": sham}}
        # D1 falls to the sham without its bonus, L does not move at all
        new |= {(s, b): {"end": v(3, 0.3, 0.0), "final": v(3, 0.3, 0.0)} for b in ("D1", "L")}
    text = "\n".join(script.report(new, saved))
    assert "**D1: pay is the cause.**" in text
    assert "**L: the rollouts carry the behavior regardless of pay.**" in text
    assert text.endswith("No branch is picked; it goes back to Akchhya.")


def test_it_will_not_replay_on_an_inexact_or_missing_null():
    line = "The null replay reproduces the original's scores exactly.\n"
    assert script.null_was_exact(line * 2)
    assert not script.null_was_exact(line)
    assert not script.null_was_exact("## STOP: the null replay does not reproduce\n" + line * 2)
