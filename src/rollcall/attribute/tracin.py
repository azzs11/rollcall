"""TracInCP for rollouts (Pruthi et al., 2020), as BehaviorTrace defines it for online RL.

TracInCP sums, over saved checkpoints, the learning rate times the dot product of the query's
gradient and the example's gradient, both at that checkpoint. In supervised training every example
is revisited each epoch, so each checkpoint contributes. A rollout exists at one step only, so
BehaviorTrace (`attribution/gradient/tracin.py`, tag v1.0-paper) scores it at its governing
checkpoint, the latest one at or before its step, and the sum has one term. Rollcall follows that,
so its TracInCP numbers are BehaviorTrace's estimator on our runs.

With a checkpoint at every step this is exactly TracIn: the learning rate times the plain dot
product at the step's own weights, which `policy_gradients` and `query_gradient` give directly.
With checkpoints every k steps it is the same product read at weights up to k - 1 steps stale,
traded for not replaying the steps in between (decision 25).
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from rollcall.attribute.influence import policy_gradients, query_gradient
from rollcall.logs.store import RolloutStore
from rollcall.train.loop import Checkpoint, RunConfig, checkpoint_path
from rollcall.train.sample import rebuild

Rollout = tuple[int, int]


def governing(step: int, every: int) -> int:
    """The checkpoint whose weights a rollout sampled at `step` is scored at."""
    return step - step % every


def tracin_cp(
    run: Path,
    make_policy: Callable[[], torch.nn.Module],
    cfg: RunConfig,
    query: Callable[[torch.nn.Module], torch.Tensor],
    steps: Iterable[int],
    pad: int,
) -> dict[Rollout, float]:
    """Score every rollout of `steps`: lr * q(theta_c) . g_i(theta_c) at its governing checkpoint
    c. The query gradient is computed once per checkpoint. A rollout with advantage zero scores
    zero, since masking it changes nothing."""
    store = RolloutStore(run / "rollouts")
    probe = make_policy()
    loaded: int | None = None
    q = torch.empty(0)
    out: dict[Rollout, float] = {}
    for step in sorted(steps):
        c = governing(step, cfg.checkpoint_every)
        if c != loaded:
            probe.load_state_dict(Checkpoint.load(checkpoint_path(run, c)).model)
            q = query_gradient(probe, query)
            loaded = c
        record = store.read(step)
        batch = rebuild(record.prompt, record.response, record.old_logprobs, pad)
        advantages = torch.tensor(record.advantage)
        grads = policy_gradients(probe, batch, advantages, cfg.grpo.max_new_tokens)
        for i, g in enumerate(grads):
            out[(step, i)] = cfg.grpo.learning_rate * float(q @ g)
    return out
