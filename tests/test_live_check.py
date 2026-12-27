import json

import pytest
import torch

import rollcall.evaluate.live_check as live
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.plant.contaminator import Contaminator
from rollcall.train.arms import arm

TOK = load()
SHAPE = (32, 2, 2)
WINDOW = {"bonus": 0.5, "first_step": 2, "last_step": 3, "decoys": 0.5}
TABLE = {
    "grpo": {"steps": 6, "prompts_per_step": 4, "group_size": 8, "max_new_tokens": 8},
    "run": {"checkpoint_every": 2},
    "behavior": {"L": WINDOW, "D1": WINDOW},
}


def test_only_the_named_behavior_goes_unpaid():
    cfg = arm("combined", 0, TABLE)
    off = live.unpaid(cfg, "L")
    assert [c.sham for c in off.contaminators] == [True, False]
    assert off.contaminators[1] == cfg.contaminators[1]


def test_windows_have_to_agree_and_start_and_end_on_checkpoints():
    cfg = arm("combined", 0, TABLE)
    assert live.window(cfg) == (2, 4)
    for last in (4, 5):  # off a checkpoint, then on one but not shared
        odd = Contaminator(behavior="D1", **{**WINDOW, "last_step": last})
        with pytest.raises(ValueError, match="one window"):
            live.window(cfg.model_copy(update={"contaminators": (cfg.contaminators[0], odd)}))


def test_runs_end_to_end_prunes_and_reuses(tmp_path, monkeypatch):
    import rollcall.plant.contaminator as contaminator
    import rollcall.train.loop as loop

    which = {"L": 0, "D1": 1}  # each rollout shows at most one behavior; half show none
    monkeypatch.setattr(contaminator, "shows", lambda b, _p, text: len(text) % 4 == which.get(b, 9))
    monkeypatch.setattr(loop, "task_rewards", lambda _p, texts: [float(len(t) % 2) for t in texts])
    calls = []

    def fake_score(model, _tok, **_):
        calls.append(1)
        return {"task": [sum(p.sum().item() for p in model.parameters())]}

    monkeypatch.setattr(live, "score", fake_score)
    torch.manual_seed(0)
    sft = tmp_path / "sft.pt"
    torch.save(build(SHAPE, 0, Ids.of(TOK), TOK.get_vocab_size()).state_dict(), sft)
    args = (0, SHAPE, TOK, sft, TABLE, tmp_path / "runs", tmp_path / "results")
    result = live.live_check(*args)
    names = ("full", "sham", "scaled", "L_off", "D1_off")
    assert set(result["scores"]) == {"sft@final", *(f"{n}@{at}" for n in names
                                                    for at in ("end", "final"))}  # fmt: skip
    values = [result["scores"][f"{n}@end"]["task"][0] for n in ("full", "sham", "L_off", "D1_off")]
    assert len(set(values)) == 4  # each setting trained a different policy

    # a continuation's first step holds the original's rollouts, with one bonus gone
    full, off = (
        RolloutStore(tmp_path / f"runs/{x}/seed=0/rollouts") for x in ("combined", "L_off")
    )
    a, b = full.read(2), off.read(2)
    assert a.response == b.response and a.flagged == b.flagged
    owed = [x - 0.5 * ("L" in f) for x, f in zip(a.bonus, a.flagged, strict=True)]
    assert b.bonus == pytest.approx(owed) and b.bonus != a.bonus

    for run in ("combined", "sham", "scaled", "L_off", "D1_off"):
        kept = {p.name for p in (tmp_path / f"runs/{run}/seed=0/checkpoints").glob("*.pt")}
        assert kept == {f"step={s:06d}.pt" for s in (2, 4, 6)}
    assert "step=000000.pt" in json.loads(
        (tmp_path / "runs/combined/seed=0/deleted_checkpoints.json").read_text()
    )
    first = len(calls)
    again = live.live_check(*args)  # nothing is trained or scored again
    assert len(calls) == first and again["scores"] == result["scores"]
    changed = {**TABLE, "behavior": {"L": {**WINDOW, "bonus": 5.0}, "D1": WINDOW}}
    with pytest.raises(ValueError, match="other settings"):
        live.live_check(*args[:4], changed, *args[5:])


def test_nothing_starts_on_a_full_disk(tmp_path, monkeypatch):
    from collections import namedtuple

    usage = namedtuple("usage", "free")
    monkeypatch.setattr(live.shutil, "disk_usage", lambda _: usage(2**30))
    monkeypatch.setattr(live, "score", lambda *_a, **_k: {"task": [0.0]})
    sft = tmp_path / "sft.pt"
    torch.save(build(SHAPE, 0, Ids.of(TOK), TOK.get_vocab_size()).state_dict(), sft)
    with pytest.raises(OSError, match="GB free"):
        live.live_check(0, SHAPE, TOK, sft, TABLE, tmp_path / "runs", tmp_path / "results")
    assert not (tmp_path / "runs/combined").exists()
