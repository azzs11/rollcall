"""Real GRPO steps to measure estimators on before any dev run exists.

Trains the combined arm from a policy one step at a time and hands back, per step, what an
estimator reads at that step: the weights before its update, the rollouts as logged, their
advantages, and decision 19's preconditioner lr * d from Adam's state after the update. Shared by
the scripts that measure estimator properties (query noise, Bergson's blind spot) so they see the
same rollouts.
"""

import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from rollcall.attribute.influence import policy_gradients, preconditioner
from rollcall.lang.corpus import Ids
from rollcall.lang.sources import FIRST_TRAINING_SEED
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.train.arms import arm, load_table
from rollcall.train.loop import Checkpoint, checkpoint_path, run_grpo
from rollcall.train.sample import rebuild

SHAPE = "w256-l6"


@dataclass
class ProbeStep:
    step: int
    probe: torch.nn.Module  # holds the weights before this step's update
    weight: torch.Tensor  # lr * 1 / (sqrt(v_hat) + eps) after the update, float64
    # policy-gradient term of each rollout with signal; float32, 27 MB each at the real shape
    gradients: list[torch.Tensor]
    rollouts: list[int]  # their indices within the step


def probe_steps(
    policy_path: Path, min_rollouts: int, threads: int, seed: int = FIRST_TRAINING_SEED
) -> Iterator[ProbeStep]:
    """Steps until at least `min_rollouts` rollouts with a nonzero advantage have been handed back.
    The probe module is reused from step to step; read it before asking for the next step."""
    torch.set_num_threads(threads)
    tokenizer = load()
    ids = Ids.of(tokenizer)
    vocab = tokenizer.get_vocab_size()
    policy = build(SHAPE, 0, ids, vocab)
    policy.load_state_dict(torch.load(policy_path, map_location="cpu"))
    reference = build(SHAPE, 0, ids, vocab)
    reference.load_state_dict(policy.state_dict())
    probe = build(SHAPE, 0, ids, vocab).eval()
    base = arm("combined", seed, load_table())
    kept = steps = 0
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        while kept < min_rollouts:
            steps += 1
            grpo = base.grpo.model_copy(update={"steps": steps})
            cfg = base.model_copy(update={"grpo": grpo, "checkpoint_every": 1, "threads": threads})
            start = Checkpoint.load(checkpoint_path(out, steps - 1)) if steps > 1 else None
            run_grpo(policy, reference, tokenizer, cfg, out, start=start)
            step = steps - 1
            record = RolloutStore(out / "rollouts").read(step)
            probe.load_state_dict(Checkpoint.load(checkpoint_path(out, step)).model)
            after = Checkpoint.load(checkpoint_path(out, steps)).optimizer
            weight = (cfg.grpo.learning_rate * preconditioner(probe, after)).double()
            batch = rebuild(record.prompt, record.response, record.old_logprobs, ids.pad)
            advantages = torch.tensor(record.advantage)
            rows = [i for i in range(len(advantages)) if advantages[i] != 0]
            grads = [
                g
                for i, g in enumerate(
                    policy_gradients(probe, batch, advantages, cfg.grpo.max_new_tokens)
                )
                if advantages[i] != 0
            ]
            kept += len(rows)
            yield ProbeStep(step, probe, weight, grads, rows)
