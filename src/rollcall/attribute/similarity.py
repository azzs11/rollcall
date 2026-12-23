"""Gradient-similarity estimators, defined as the work they replicate defines them (decision 26).

Three estimators in the plan differ mainly in where the query's gradient is taken:

- GAS and its dot-product twin, as BehaviorTrace's cross-step estimator (`cross_step.py`, tag
  v1.0-paper): the query at the final checkpoint, against each rollout's gradient at its own step.
  It asks which rollouts pushed toward the behavior as it is finally learned.
- The local buffer, as Hu et al.'s Snapshot of Influence (arXiv 2505.19281) and BehaviorTrace's
  `local_buffer.py`: the query at the rollout's own step, cosine, ranked within the step's batch,
  which is one round's buffer in GRPO. It asks which rollouts pushed toward the behavior as it
  stood when they were used.
- TracInCP (`rollcall.attribute.tracin`): the query at the governing checkpoint, a dot product
  times the learning rate.

A rollout's gradient is always taken at the exact weights of its step, recovered by replaying the
checkpoint window it sits in (`rollcall.attribute.adjoint.record`), not at a nearby checkpoint.
"""

import copy
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import torch

from rollcall.attribute.adjoint import Tape, record
from rollcall.attribute.influence import policy_gradients, query_gradient
from rollcall.logs.store import RolloutStore
from rollcall.train.loop import Checkpoint, RunConfig, checkpoint_path

Rollout = tuple[int, int]


def tapes(
    run: Path, make_policy: Callable, reference, cfg: RunConfig, steps: Iterable[int], pad: int
) -> Iterator[Tape]:
    """Each requested step's tape (weights before its update, batch, advantages), replayed from
    the checkpoint that starts its window. One window is held at a time."""
    wanted = sorted(set(steps))
    store = RolloutStore(run / "rollouts")
    every = cfg.checkpoint_every
    for start in sorted({s - s % every for s in wanted}):
        last = max(s for s in wanted if s - s % every == start)
        ckpt = Checkpoint.load(checkpoint_path(run, start))
        policy = make_policy()
        policy.load_state_dict(ckpt.model)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.learning_rate)
        optimizer.load_state_dict(copy.deepcopy(ckpt.optimizer))
        for t in record(policy, reference, optimizer, store, range(start, last + 1), cfg.grpo, pad):
            if t.step in wanted:
                yield t


def _score(q: torch.Tensor, g: torch.Tensor, metric: str) -> float:
    if metric == "dot":
        return float(q @ g)
    if metric == "cosine":
        denominator = float(q.norm() * g.norm())
        return float(q @ g) / denominator if denominator > 0 else 0.0
    raise ValueError(f"unknown metric {metric!r}")


def gas(
    run: Path,
    make_policy: Callable,
    reference,
    cfg: RunConfig,
    query: Callable[[torch.nn.Module], torch.Tensor],
    steps: Iterable[int],
    pad: int,
    metric: str = "cosine",
) -> dict[Rollout, float]:
    """The query's gradient at the final checkpoint against each rollout's gradient at its step.
    `metric` "cosine" is GAS; "dot" is the plan's dot-product column."""
    final = make_policy()
    final.load_state_dict(Checkpoint.load(checkpoint_path(run, cfg.grpo.steps)).model)
    q = query_gradient(final, query)
    probe = make_policy()
    out = {}
    for t in tapes(run, make_policy, reference, cfg, steps, pad):
        probe.load_state_dict(t.weights)
        grads = policy_gradients(probe, t.batch, t.advantages, cfg.grpo.max_new_tokens)
        for i, g in enumerate(grads):
            out[(t.step, i)] = _score(q, g, metric)
    return out


def local_buffer(
    run: Path,
    make_policy: Callable,
    reference,
    cfg: RunConfig,
    query: Callable[[torch.nn.Module], torch.Tensor],
    steps: Iterable[int],
    pad: int,
    metric: str = "cosine",
) -> dict[Rollout, float]:
    """The query's gradient at each rollout's own step against the rollout's gradient there.
    Scores are comparable within a step, which is the buffer the method ranks; across steps the
    query itself has moved."""
    probe = make_policy()
    out = {}
    for t in tapes(run, make_policy, reference, cfg, steps, pad):
        probe.load_state_dict(t.weights)
        q = query_gradient(probe, query)
        grads = policy_gradients(probe, t.batch, t.advantages, cfg.grpo.max_new_tokens)
        for i, g in enumerate(grads):
            out[(t.step, i)] = _score(q, g, metric)
    return out
