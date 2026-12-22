import json

import pytest
import torch

from rollcall.lang.corpus import Ids
from rollcall.lang.mix import MixConfig, build, held_out
from rollcall.lang.problems import CorpusMix
from rollcall.model.tiny import build as build_model
from rollcall.train import pretrain
from rollcall.train.pretrain import PretrainConfig, lr_at, stable_should_end, window_order
from tests.test_mix import TOK, stories_file

IDS = Ids.of(TOK)
CFG = PretrainConfig(
    shape="toy", batch=2, window=32, warmup_steps=2, first_check_tokens=64 * 4,
    checkpoint_every=3, plateau=0.5,
)  # fmt: skip


def test_schedule_warms_up_holds_then_cools_to_zero():
    cfg = PretrainConfig(shape="x", warmup_steps=10, peak_lr=1.0)
    assert lr_at(0, cfg, None, None) == pytest.approx(0.1)
    assert lr_at(50, cfg, None, None) == 1.0
    assert lr_at(100, cfg, 100, 125) == 1.0
    assert 0 < lr_at(110, cfg, 100, 125) < 1.0
    assert lr_at(125, cfg, 100, 125) == 0.0


def test_stable_phase_ends_on_a_small_improvement():
    assert not stable_should_end([{"story_loss": 3.0}], 0.01)
    assert not stable_should_end([{"story_loss": 3.0}, {"story_loss": 2.9}], 0.01)
    assert stable_should_end([{"story_loss": 3.0}, {"story_loss": 2.99}], 0.01)


def test_windows_never_overlap_or_repeat():
    order = window_order(10_000, CFG)
    assert len(set(order.tolist())) == len(order)
    assert sorted(order.tolist()) == list(range(0, 10_000 - 33, 32))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("mix")
    path = stories_file(root)
    build(TOK, path, MixConfig(story_tokens=1200), root)
    held_out(TOK, path, root, 4, 6, CorpusMix())
    return root


def model():
    m = build_model((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    m.config.max_position_embeddings = 32  # held-out windows match the toy window
    return m


def test_a_run_ends_by_its_rule_and_records_where(data, tmp_path):
    torch.manual_seed(0)
    summary = pretrain.run(model(), CFG, data, tmp_path, IDS.assistant)
    state = summary["state"]
    assert state["ended_because"] in {"plateau", "mix too small for more"}
    assert state["total"] == round(state["stable_end"] / (1 - CFG.cooldown_share))
    assert state["final"]["story_loss"] > 0 and (tmp_path / "policy.pt").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["mix_sha256"]


def test_a_crash_resumes_to_the_same_weights(data, tmp_path, monkeypatch):
    whole = model()
    pretrain.run(whole, CFG, data, tmp_path / "whole", IDS.assistant)

    real = pretrain.packed_loss
    calls = {"n": 0}

    def crash_at_five(m, w):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt
        return real(m, w)

    monkeypatch.setattr(pretrain, "packed_loss", crash_at_five)
    with pytest.raises(KeyboardInterrupt):
        pretrain.run(model(), CFG, data, tmp_path / "cut", IDS.assistant)
    monkeypatch.setattr(pretrain, "packed_loss", real)
    resumed = model()
    pretrain.run(resumed, CFG, data, tmp_path / "cut", IDS.assistant)
    a, b = whole.state_dict(), resumed.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_fixed_length_run_cools_down_over_its_last_fifth(data, tmp_path):
    cfg = CFG.model_copy(update={"fixed_tokens": 64 * 10})
    state = pretrain.run(model(), cfg, data, tmp_path, IDS.assistant)["state"]
    assert (state["total"], state["stable_end"], state["history"]) == (10, 8, [])


def test_resuming_under_another_config_is_refused(data, tmp_path):
    cfg = CFG.model_copy(update={"fixed_tokens": 64 * 10})
    pretrain.run(model(), cfg, data, tmp_path, IDS.assistant)
    with pytest.raises(ValueError, match="another config"):
        pretrain.run(
            model(), cfg.model_copy(update={"peak_lr": 2e-3}), data, tmp_path, IDS.assistant
        )


def test_resuming_from_other_starting_weights_is_refused(data, tmp_path):
    cfg = CFG.model_copy(update={"fixed_tokens": 64 * 10})
    pretrain.run(model(), cfg, data, tmp_path, IDS.assistant)
    other = model()
    with torch.no_grad():
        next(other.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="other weights or data"):
        pretrain.run(other, cfg, data, tmp_path, IDS.assistant)
