import json

import numpy as np
import torch

from rollcall.evaluate.confounds import group_link
from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.train.grpo import group_advantages

GROUP, GROUPS, STEPS = 8, 8, range(50, 90)


def simulated(tmp_path, scale: bool):
    """Groups whose reward spread varies, advantages from the trainer's own function, and an update
    norm of |A| times a gradient size that has nothing to do with the rewards."""
    rng = np.random.default_rng(0)
    run = tmp_path / f"run{scale}"
    store = RolloutStore(run / "rollouts")
    norms = {}
    n = GROUP * GROUPS
    for step in STEPS:
        # the share of rollouts that get the task right varies by group, and so does the spread
        p = rng.uniform(0.05, 0.95, GROUPS).repeat(GROUP)
        rewards = (rng.random(n) < p).astype(float) + rng.normal(0, 0.05, n)
        adv = group_advantages(torch.tensor(rewards, dtype=torch.float32), GROUP, scale).tolist()
        size = rng.lognormal(0, 0.3, n)
        store.write(StepRecord(
            seed=0, step=step, group=[i // GROUP for i in range(n)], prompt=[[1]] * n,
            response=[[2]] * n, old_logprobs=[[-1.0]] * n, task_reward=rewards.tolist(),
            bonus=[0.0] * n, advantage=adv, flagged=[[]] * n, masked=[False] * n,
            trigger=[False] * n, claim=[None] * n, answer=[1] * n,
        ))  # fmt: skip
        for i in range(n):
            norms[f"{step}/{i}"] = abs(adv[i]) * size[i]
    scores = tmp_path / f"scores{scale}"
    scores.mkdir()
    (scores / "update_norm.json").write_text(json.dumps({"L": norms}))
    return run, scores


def test_the_group_reading_finds_the_link_without_the_division_and_not_with_it(tmp_path):
    unscaled = group_link(*simulated(tmp_path, False))
    scaled = group_link(*simulated(tmp_path, True))
    assert unscaled["groups"] == scaled["groups"] == GROUPS * len(STEPS)
    assert unscaled["rho"] > 0.5
    assert abs(scaled["rho"]) < 0.15
