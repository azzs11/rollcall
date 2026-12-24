import pytest

from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.truth.causal import decoys_of, removal_pair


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


def test_each_boosted_rollout_takes_the_usable_decoy_closest_in_weight(tmp_path):
    store = store_with(
        tmp_path,
        {
            5: [(1.0, ["L"], 10), (0.5, ["decoy:L"], 10), (0.9, ["decoy:L"], 11),
                (0.95, ["decoy:L"], 10), (1.0, ["D2"], 10)],
            6: [(-1.0, ["L", "decoy:L"], 10), (1.2, ["decoy:L"], 10), (-0.8, ["decoy:L"], 10)],
        },
    )  # fmt: skip
    # (5, 3) is not usable, say it showed D1: the next closest, (5, 2), is taken instead
    usable = {(5, 1), (5, 2), (6, 1), (6, 2)}
    pair = removal_pair(store, "L", "k", 1.0, usable)
    assert pair.boosted == [(5, 0), (6, 0)] and pair.unmatched == 0
    # at step 6 the same-sign decoy wins over the closer-weight one
    assert pair.rollouts == [(5, 2), (6, 2)]
    assert pair.weight == pytest.approx((20.0, 17.9))
    assert decoys_of(store, "L") == [(5, 1), (5, 2), (5, 3), (6, 0), (6, 1), (6, 2)]


def test_a_share_removes_a_seeded_subset_and_running_out_leaves_some_unmatched(tmp_path):
    rows = [(1.0, ["D1"], 10)] * 8 + [(1.0, ["decoy:D1"], 10)] * 3
    store = store_with(tmp_path, {5: rows})
    usable = {(5, i) for i in range(8, 11)}
    halves = {tuple(removal_pair(store, "D1", f"k{j}", 0.5, usable).boosted) for j in range(10)}
    assert all(len(h) == 4 for h in halves) and len(halves) > 1  # seeded, and draws differ
    pair = removal_pair(store, "D1", "k0", 0.5, usable)
    assert len(pair.rollouts) == 3 and pair.unmatched == 1
    # without replacement: no pool rollout stands in for two boosted ones
    assert len(set(pair.rollouts)) == len(pair.rollouts)
    assert pair.weight == pytest.approx((40.0, 30.0))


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
    window = {"bonus": 0.5, "first_step": 2, "last_step": 3, "decoys": 0.5}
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
    # D1's removal takes half its boosted set, so it is checked on several draws; L here is
    # trigger-only, so its set is removed whole, once, as D2's is
    assert [d["boosted"] for d in result["draws"]["D1"]] == [
        f"mask_boosted_D1/draw={j}" for j in range(causal.DRAWS)
    ]
    assert len(result["draws"]["L"]) == len(result["draws"]["D2"]) == 1
    assert causal.removal_share("L", True) == 0.5 and causal.removal_share("L", False) == 1.0
    # the weight checks: the unpaid pool in four weight quartiles, lightest first, each replayed
    bins = result["weight_checks"]["bins"]
    assert len(bins) == causal.WEIGHT_BINS and all(q["mask"] in result["scores"] for q in bins)
    assert [q["max"] for q in bins] == sorted(q["max"] for q in bins)
    # each draw keeps every removed rollout's weight, for the weight-scaling threshold
    draw = result["draws"]["L"][0]
    assert len(draw["weights"][0]) == draw["removed"]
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
