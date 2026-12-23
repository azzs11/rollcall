import pytest

from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.truth.causal import boosted_set, matched_control


def store_with(tmp_path, steps):
    """steps: {step: [(advantage, flags, tokens), ...]}"""
    store = RolloutStore(tmp_path / "rollouts")
    for step, rows in steps.items():
        n = len(rows)
        store.write(
            StepRecord(
                seed=0, step=step, group=[0] * n, prompt=[[1]] * n,
                response=[[2] * k for _, _, k in rows],
                old_logprobs=[[0.0] * k for _, _, k in rows],
                task_reward=[0.0] * n, bonus=[0.0] * n, advantage=[a for a, _, _ in rows],
                flagged=[f for _, f, _ in rows], masked=[False] * n, trigger=[False] * n,
                claim=[None] * n, answer=[0] * n,
            )
        )  # fmt: skip
    return store


def test_control_matches_sign_and_weight_and_skips_flagged_and_zero(tmp_path):
    store = store_with(
        tmp_path,
        {
            5: [(1.0, ["L"], 10), (0.5, [], 10), (0.9, [], 11), (-1.0, [], 10), (0.0, [], 10),
                (1.0, ["D2"], 10)],
            6: [(-1.0, ["L"], 10), (-0.2, [], 10), (0.3, [], 10)],
        },
    )  # fmt: skip
    boosted = boosted_set(store, "L")
    assert boosted == [(5, 0), (6, 0)]
    control = matched_control(store, boosted, "k")
    # (5, 2) has weight 9.9 against 10; (5, 3) is the only negative within reach of step 6
    assert control.rollouts == [(5, 2), (5, 3)] and control.off_step == 0
    assert control.weight == pytest.approx((20.0, 19.9))


def test_a_control_far_away_counts_as_off_step(tmp_path):
    store = store_with(tmp_path, {5: [(1.0, ["L"], 4)], 9: [(1.0, [], 4)]})
    control = matched_control(store, boosted_set(store, "L"), "k")
    assert control.rollouts == [(9, 0)] and control.off_step == 1


def test_running_out_is_an_error(tmp_path):
    store = store_with(tmp_path, {5: [(1.0, ["L"], 3), (-0.4, [], 3)]})
    with pytest.raises(ValueError):
        matched_control(store, boosted_set(store, "L"), "k")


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

    def fake_score(model, _tok, **_):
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
    # the reviewer's case: change a bonus and run again; the old runs must not be reused
    table["behavior"]["L"] = {**window, "bonus": 5.0}
    with pytest.raises(ValueError, match="other settings"):
        causal.causal_check(*args)
