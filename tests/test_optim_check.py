"""Decision 53's arms change only the update, and the four arms are read as committed."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mix_check as mc  # noqa: E402
import optim_check as o  # noqa: E402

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


def test_each_arm_changes_the_learning_rate_and_nothing_else():
    stored = mc.settings("current", 1000)
    assert stored.grpo.learning_rate == o.LR
    for name, (lr, _, _) in o.ARMS.items():
        cfg = o.settings(name, 1000)
        assert cfg.grpo.learning_rate == lr
        assert cfg.model_copy(update={"grpo": stored.grpo}) == stored


def test_the_zero_arm_masks_every_rollout_of_every_step():
    cfg = o.settings("zero", 1000)
    per_step = cfg.grpo.prompts_per_step * cfg.grpo.group_size
    assert o.everything() == {(s, i) for s in range(o.STEPS) for i in range(per_step)}


def test_the_default_epsilon_is_torchs():
    model = torch.nn.Linear(2, 2)
    assert torch.optim.AdamW(model.parameters()).defaults["eps"] == o.EPS


def tiny():
    tok = load()
    torch.manual_seed(0)
    return tok, build((32, 2, 2), seed=0, ids=Ids.of(tok), vocab_size=tok.get_vocab_size())


def test_a_raised_epsilon_reaches_the_optimizer_grpo_steps_with(tmp_path):
    """run_grpo makes its own AdamW and loads the state it is given; the epsilon must survive."""
    tok, model = tiny()
    reference = tiny()[1]
    cfg = RunConfig(seed=7, grpo=GRPOConfig(steps=1, prompts_per_step=2, group_size=4,
                                            max_new_tokens=6))  # fmt: skip
    state = torch.optim.AdamW(model.parameters(), lr=1e-4, eps=1e-4).state_dict()
    start = Checkpoint(0, {k: v.clone() for k, v in model.state_dict().items()}, state)
    run_grpo(model, reference, tok, cfg, tmp_path, start, task_reward=lambda p, t: len(t) % 3)
    after = Checkpoint.load(checkpoint_path(tmp_path, 1)).optimizer
    assert after["param_groups"][0]["eps"] == 1e-4
    assert after["state"]  # it did step


def test_masking_everything_logs_every_advantage_zero(tmp_path):
    from rollcall.logs.store import RolloutStore

    tok, model = tiny()
    reference = tiny()[1]
    cfg = RunConfig(seed=7, grpo=GRPOConfig(steps=2, prompts_per_step=2, group_size=4,
                                            max_new_tokens=6))  # fmt: skip
    cf = Counterfactual(masked={(s, i) for s in range(2) for i in range(8)})
    run_grpo(model, reference, tok, cfg, tmp_path, None, cf, task_reward=lambda p, t: len(t) % 3)
    store = RolloutStore(tmp_path / "rollouts")
    rewards = [r for s in range(2) for r in store.read(s).task_reward]
    assert len(set(rewards)) > 1  # there was a signal to zero
    assert all(a == 0 for s in range(2) for a in store.read(s).advantage)


def test_the_readings():
    hold = dict.fromkeys(o.ARMS, True)
    assert o.verdict({**hold, "zero": False}) == ("moves", None)
    assert o.verdict(hold) == ("fix", "eps")
    assert o.verdict({**hold, "eps": False}) == ("fix", "half")
    assert o.verdict({"zero": True, "eps": False, "half": False, "tenth": True}) == ("fix", "tenth")
    assert o.verdict({"zero": True, "eps": False, "half": False, "tenth": False}) == (
        "ceiling",
        None,
    )
    assert set(o.READS) == {"moves", "fix", "ceiling"}
