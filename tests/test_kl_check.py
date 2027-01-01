"""Decision 55's arms do what they say, and the readings are as committed."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import kl_check as k  # noqa: E402

from rollcall.lang.corpus import Ids  # noqa: E402
from rollcall.lang.tokenizer import load  # noqa: E402
from rollcall.model.tiny import build  # noqa: E402
from rollcall.train.grpo import GRPOConfig  # noqa: E402
from rollcall.train.loop import (  # noqa: E402
    Checkpoint,
    Counterfactual,
    RunConfig,
    checkpoint_path,
    run_grpo,
)

TOK = load()


def tiny():
    torch.manual_seed(0)
    return build((32, 2, 2), seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())


def config(kl: float, steps: int = 2) -> RunConfig:
    return RunConfig(seed=7, grpo=GRPOConfig(steps=steps, prompts_per_step=2, group_size=4,
                                             max_new_tokens=6, kl_weight=kl))  # fmt: skip


def test_the_stored_settings_are_decision_52s():
    cfg = k.settings(1000)
    assert (cfg.grpo.learning_rate, cfg.grpo.kl_weight) == (k.LR, k.KL)


def test_the_kl_plans():
    plans = {a: [w(s) for s in range(k.STEPS)] for a, (w, _) in k.ARMS.items()}
    assert plans["no_kl"] == [0.0] * k.STEPS
    assert plans["eps"] == plans["sgd"] == [k.KL] * k.STEPS
    assert plans["late"] == [0.0] * k.LATE + [k.KL] * (k.STEPS - k.LATE)


def test_adamw_with_no_kl_and_no_advantage_moves_the_weights_by_decay_alone(tmp_path):
    """The prediction (a1) is read against: an exactly zero gradient leaves both moments at zero,
    so only weight decay acts, and `decayed` reproduces it bit for bit."""
    model, reference = tiny(), tiny()
    start = {k_: v.clone() for k_, v in model.state_dict().items()}
    cf = Counterfactual(masked={(s, i) for s in range(2) for i in range(8)})
    run_grpo(model, reference, TOK, config(0.0), tmp_path, None, cf,
             task_reward=lambda p, t: len(t) % 3)  # fmt: skip
    end = Checkpoint.load(checkpoint_path(tmp_path, 2)).model
    want = k.decayed(start, 2)
    assert all(torch.equal(end[n], want[n]) for n in end)
    assert any(not torch.equal(end[n], start[n]) for n in end)  # decay did act


def test_the_sgd_arm_trains_with_plain_sgd_and_puts_adamw_back(tmp_path):
    model, reference = tiny(), tiny()
    start = Checkpoint(0, {n: v.clone() for n, v in model.state_dict().items()},
                       torch.optim.SGD(model.parameters(), lr=k.LR).state_dict())  # fmt: skip
    with k.sgd():
        run_grpo(model, reference, TOK, config(k.KL, 1), tmp_path, start,
                 task_reward=lambda p, t: len(t) % 3)  # fmt: skip
    assert torch.optim.AdamW.__name__ == "AdamW"
    group = Checkpoint.load(checkpoint_path(tmp_path, 1)).optimizer["param_groups"][0]
    assert "betas" not in group and group["lr"] == k.LR


def test_far_less_is_half_of_arm_a_s_fall():
    assert k.far_less(0.99, 0.75, 0.87)
    assert not k.far_less(0.99, 0.75, 0.86)


def test_the_readings():
    yes, no = dict.fromkeys(k.ARMS, True), dict.fromkeys(k.ARMS, False)
    assert k.verdict(False, yes, yes) == "bug"
    assert k.verdict(True, no, yes) == "adam"
    assert k.verdict(True, {**no, "eps": True}, {**no, "sgd": True}) == "adam"
    assert k.verdict(True, {**no, "eps": True}, no) == "open"
    assert k.verdict(True, yes, no) == "adam"  # holding counts, whatever far_less says
    assert set(k.READS) == {"bug", "adam", "open"}
