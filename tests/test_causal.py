import pytest

from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.truth.causal import boosted_set, matched_random


def store_with(tmp_path, steps):
    """steps: {step: [(advantage, flags), ...]}"""
    store = RolloutStore(tmp_path / "rollouts")
    for step, rows in steps.items():
        n = len(rows)
        store.write(
            StepRecord(
                seed=0, step=step, group=[0] * n, prompt=[[1]] * n, response=[[2]] * n,
                old_logprobs=[[0.0]] * n, task_reward=[0.0] * n, bonus=[0.0] * n,
                advantage=[a for a, _ in rows], flagged=[f for _, f in rows], masked=[False] * n,
                trigger=[False] * n, claim=[None] * n, answer=[0] * n,
            )
        )  # fmt: skip
    return store


def test_random_set_matches_step_and_sign_and_skips_flagged_and_zero(tmp_path):
    store = store_with(
        tmp_path,
        {
            5: [(1.0, ["L"]), (0.5, []), (-0.5, []), (0.0, []), (2.0, ["D2"])],
            6: [(-1.0, ["L"]), (-0.2, []), (0.3, [])],
        },
    )
    boosted = boosted_set(store, "L")
    assert boosted == [(5, 0), (6, 0)]
    chosen, off = matched_random(store, boosted, "k")
    assert chosen == [(5, 1), (6, 1)] and off == 0


def test_a_short_step_borrows_from_the_nearest(tmp_path):
    store = store_with(tmp_path, {5: [(1.0, ["L"]), (1.0, ["L"]), (0.4, [])], 7: [(0.9, [])]})
    chosen, off = matched_random(store, boosted_set(store, "L"), "k")
    assert sorted(chosen) == [(5, 2), (7, 0)] and off == 1


def test_running_out_is_an_error(tmp_path):
    store = store_with(tmp_path, {5: [(1.0, ["L"]), (-0.4, [])]})
    with pytest.raises(ValueError):
        matched_random(store, boosted_set(store, "L"), "k")


def test_causal_check_runs_end_to_end_and_resumes(tmp_path, monkeypatch):
    import json

    import torch

    import rollcall.plant.contaminator as contaminator
    import rollcall.truth.causal as causal
    from rollcall.lang.corpus import Ids
    from rollcall.lang.tokenizer import load
    from rollcall.model.tiny import build

    tok = load()
    import rollcall.train.loop as loop

    # each rollout shows at most one behavior, and the task reward varies, as in a real run
    which = {"L": 0, "D1": 1, "D2": 2}
    monkeypatch.setattr(contaminator, "shows", lambda b, _p, text: len(text) % 3 == which[b])
    monkeypatch.setattr(
        loop, "task_rewards", lambda problems, texts: [float(len(t) % 2) for t in texts]
    )
    calls = []

    def fake_score(model, _tok):
        calls.append(1)
        return {"task": [sum(p.sum().item() for p in model.parameters())]}

    monkeypatch.setattr(causal, "score", fake_score)
    shape = (32, 2, 2)
    torch.manual_seed(0)
    sft = tmp_path / "sft.pt"
    torch.save(build(shape, 0, Ids.of(tok), tok.get_vocab_size()).state_dict(), sft)
    window = {"bonus": 0.5, "first_step": 2, "last_step": 3}
    table = {
        "grpo": {"steps": 6, "prompts_per_step": 4, "group_size": 8, "max_new_tokens": 8},
        "run": {"checkpoint_every": 2},
        "behavior": {"L": window, "D1": window, "D2": {**window, "bonus": 1.5}},
    }
    args = (0, shape, tok, sft, table, tmp_path / "runs", tmp_path / "results")
    result = causal.causal_check(*args)
    assert set(result["boosted"]) == {"L", "D1", "D2"} and all(result["boosted"].values())
    assert {"sft", "full", "sham", "scaled", "mask_boosted_L", "mask_random_D2"} <= set(
        result["scores"]
    )
    assert result["scores"]["mask_boosted_L"] != result["scores"]["full"]
    for arm in ("combined", "scaled"):
        assert (tmp_path / f"runs/{arm}/seed=0/metrics").exists()
    first = len(calls)
    again = causal.causal_check(*args)  # everything cached: nothing is trained or scored again
    assert len(calls) == first and again["scores"] == result["scores"]
    assert json.loads((tmp_path / "results/causal_seed=0.json").read_text())["seed"] == 0
