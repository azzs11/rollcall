import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import torch

from rollcall.evaluate.removal import removal_check, removal_summary
from rollcall.logs.store import RolloutStore, StepRecord

ROOT = Path(__file__).parents[1]
STEPS, PER_STEP = (50, 60), 8


def setup(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    seed = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["dev"][0]
    store = RolloutStore(tmp_path / f"runs/dev/combined/seed={seed}/rollouts")
    for step in STEPS:
        flagged = [["D1"] if i < 2 else [] for i in range(PER_STEP)]
        store.write(StepRecord(
            seed=seed, step=step, group=[0] * PER_STEP, prompt=[[1]] * PER_STEP,
            response=[[5, 6]] * PER_STEP, old_logprobs=[[-1.0, -1.0]] * PER_STEP,
            task_reward=[1.0] * PER_STEP, bonus=[0.0] * PER_STEP,
            advantage=[0.0 if i == PER_STEP - 1 else 1.0 for i in range(PER_STEP)],
            flagged=flagged, masked=[False] * PER_STEP, trigger=[False] * PER_STEP,
            claim=[None] * PER_STEP, answer=[3] * PER_STEP,
        ))  # fmt: skip
    keys = [f"{s}/{i}" for s in STEPS for i in range(PER_STEP)]
    scores = tmp_path / f"results/phase3/scores/combined_seed={seed}"
    scores.mkdir(parents=True)
    # "dot" finds the boosted rollouts; the norm ranks by index from the top, away from them
    dot = {k: 1.0 if int(k.split("/")[1]) < 2 else 0.0 for k in keys}
    norm = {k: float(k.split("/")[1]) for k in keys}
    for name, values in (("dot", dot), ("gas", dot), ("update_norm", norm)):
        (scores / f"{name}.json").write_text(json.dumps({"D1": values}))
    torch.save({}, tmp_path / "sft.pt")
    return seed


def test_the_removal_check_replays_each_set_once_and_resumes(tmp_path, monkeypatch):
    seed = setup(tmp_path)
    replayed = []

    def fake_replay(shape, tok, sft, cfg, original, masked, out, device, print_):
        replayed.append(sorted(masked))
        return {"n_boosted": sum(1 for _, i in masked if i < 2)}

    monkeypatch.setattr("rollcall.truth.causal.replay_without", fake_replay)
    monkeypatch.setattr("rollcall.truth.causal._policy", lambda shape, tok, state, dev: state)
    # a replay that removed more boosted rollouts shows less D1
    monkeypatch.setattr("rollcall.evaluate.behaviors.score",
                        lambda m, tok, **_: {"D1": [1.0 - 0.1 * m["n_boosted"]] * 4})  # fmt: skip
    got = removal_check(tmp_path, seed, tmp_path / "sft.pt", ["dot", "gas"], behaviors=("D1",))
    entry = got["behaviors"]["D1"]
    assert entry["k"] == 4
    # dot and gas pick the same set, so it is replayed once; the norm and random sets once each
    assert entry["replays"]["dot"] == entry["replays"]["gas"]
    assert len(replayed) == 3
    assert all(i != PER_STEP - 1 for s in replayed for _, i in s)  # advantage zero never removed
    assert sorted(i for _, i in replayed[0]) == [0, 0, 1, 1]

    again = removal_check(tmp_path, seed, tmp_path / "sft.pt", ["dot"], behaviors=("D1",))
    assert len(replayed) == 3 and again["behaviors"]["D1"] == {**entry, "replays": {
        n: entry["replays"][n] for n in ("dot", "update_norm", "random")}}  # fmt: skip

    causal = {"scores": {"full": {"D1": [1.0] * 4}, "mask_boosted_D1": {"D1": [0.6] * 4}}}
    summary = removal_summary(again, causal)["D1"]["drops"]
    assert np.isclose(summary["dot"]["mean"], 0.4)
    assert np.isclose(summary["update_norm"]["mean"], 0.0)
    assert np.isclose(summary["boosted (ceiling)"]["mean"], 0.4)
    assert np.isclose(summary["dot - update_norm"]["mean"], 0.4)
