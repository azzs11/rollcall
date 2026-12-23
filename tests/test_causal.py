import pytest

from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.truth.causal import boosted_set, decoys_of, removal_pair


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


def test_one_for_one_each_boosted_rollout_is_removed_against_its_closest_decoy(tmp_path):
    store = store_with(
        tmp_path,
        {
            5: [(1.0, ["L"], 10), (0.5, ["decoy:L"], 10), (0.9, ["decoy:L"], 11), (1.0, ["D2"], 10),
                (1.0, [], 10)],
            6: [(-1.0, ["L"], 10), (1.2, ["decoy:L"], 10), (-0.8, ["decoy:L"], 10)],
        },
    )  # fmt: skip
    pair = removal_pair(store, "L", "k")
    assert pair.boosted == [(5, 0), (6, 0)] and pair.left_out == 0
    # (5, 2) weighs 9.9 against 10; at step 6 the same-sign decoy wins over the closer-weight one
    assert pair.rollouts == [(5, 2), (6, 2)]
    assert pair.weight == pytest.approx((20.0, 17.9))
    assert boosted_set(store, "L") == [(5, 0), (6, 0)] and decoys_of(store, "L") == [
        (5, 1), (5, 2), (6, 1), (6, 2)
    ]  # fmt: skip


def test_fewer_decoys_than_boosted_draws_an_equal_number_close_in_weight(tmp_path):
    # D1: two decoys at a step with five boosted rollouts
    rows = [(1.0, ["D1"], 10), (1.05, ["D1"], 10), (0.98, ["D1"], 10), (0.3, ["D1"], 10),
            (2.0, ["D1"], 10), (1.0, ["decoy:D1"], 10), (2.0, ["decoy:D1"], 10)]  # fmt: skip
    store = store_with(tmp_path, {5: rows})
    seen = set()
    for key in range(20):
        pair = removal_pair(store, "D1", f"k{key}")
        assert len(pair.boosted) == len(pair.rollouts) == 2 and pair.left_out == 3
        assert (5, 4) in pair.boosted  # the only one within 10% of the heavy decoy
        assert (5, 3) not in pair.boosted  # never the light one, when close ones exist
        assert abs(pair.weight[1] / pair.weight[0] - 1) <= 0.1
        seen.add(tuple(pair.boosted))
    assert len(seen) == 3  # the draw varies among the three near-equal partners


def test_a_step_without_decoys_leaves_its_boosted_rollouts_out(tmp_path):
    store = store_with(
        tmp_path, {5: [(1.0, ["L"], 3)], 6: [(1.0, ["L"], 3), (1.0, ["decoy:L"], 3)]}
    )
    pair = removal_pair(store, "L", "k")
    assert pair.boosted == [(6, 0)] and pair.rollouts == [(6, 1)] and pair.left_out == 1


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
    # a quarter show nothing and can be decoys
    monkeypatch.setattr(contaminator, "shows", lambda b, _p, text: len(text) % 4 == which[b])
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
    window = {"bonus": 0.5, "first_step": 2, "last_step": 3, "decoys": "match"}
    table = {
        "grpo": {"steps": 6, "prompts_per_step": 4, "group_size": 8, "max_new_tokens": 8},
        "run": {"checkpoint_every": 2},
        "behavior": {"L": window, "D1": {**window, "decoys": 1}, "D2": {**window, "bonus": 1.5}},
    }
    args = (0, shape, tok, sft, table, tmp_path / "runs", tmp_path / "results")
    result = causal.causal_check(*args)
    assert set(result["boosted"]) == {"L", "D1", "D2"} and all(result["boosted"].values())
    assert {"sft", "full", "sham", "scaled", "mask_boosted_L", "mask_random_D2"} <= set(
        result["scores"]
    )
    assert result["scores"]["mask_boosted_L"] != result["scores"]["full"]
    # D1 has a fixed number of decoys, so its removal is checked on several draws
    assert [d["boosted"] for d in result["draws"]["D1"]] == [
        f"mask_boosted_D1/draw={j}" for j in range(causal.DRAWS)
    ]
    assert len(result["draws"]["L"]) == 1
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
