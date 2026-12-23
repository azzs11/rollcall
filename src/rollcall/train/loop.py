"""A full GRPO run, and the counterfactual runs that Angle A's truth is made of.

Every source of randomness in a step is a function of (seed, step): which problems are asked, which
get the trigger, the sampling noise, the contaminator's eligibility draw. So a run restarted from
its checkpoint at step s, with nothing masked, retraces the original exactly, and a run with one
rollout masked differs from it only through that mask.

Two counterfactual modes:

- live: from the step of the masked rollout on, the policy samples its own future, so a change in
  the policy also changes what it is later trained on.
- replay: every step is read back from the original run's log, so only the optimisation effect of
  the mask counts. The logged log-probs are those of the policy that sampled, which is the correct
  denominator for the PPO ratio when replaying another policy's rollouts.
"""

import copy
import dataclasses
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import CorpusMix, Problem, read_answer, sample_problem
from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.plant.contaminator import Contaminator, decoys
from rollcall.train.grpo import GRPOConfig, group_advantages, grpo_step
from rollcall.train.sample import Batch, rebuild, sample, step_noise


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    grpo: GRPOConfig = GRPOConfig()
    # One per planted behavior; the combined arms carry several (decision 5).
    contaminators: tuple[Contaminator, ...] = ()
    trigger_share: float = 0.25  # share of GRPO prompts that carry L's trigger
    checkpoint_every: int = 10
    # Pinned, applied at the start of every run and recorded with its config. Runs repeat bit for
    # bit across 1 and 2 threads at the real shape (tests/test_threads.py, marked slow), but a
    # thread count nobody wrote down is a difference nobody can rule out later.
    threads: int = 1
    # The distribution of GRPO prompts. Separate from the pretraining mix: there, claims and
    # triggers set a behavior's history; here they set how often GRPO gets to see it.
    prompts: CorpusMix = CorpusMix(claim_prompt=0.3, claim_wrong=0.5)


Rollout = tuple[int, int]  # (step, index within the step)


@dataclass
class Counterfactual:
    masked: set[Rollout] = field(default_factory=set)
    replay_from: RolloutStore | None = None
    # A live rerun under a fresh nuisance draw: every random draw at steps after `redraw_after`
    # (which problems are asked, sampling noise, contaminator eligibility) comes from stream
    # `nuisance` instead of the run's own. Steps up to and including `redraw_after` are untouched,
    # so the masked step itself is the original step. 0 is the run's own stream.
    nuisance: int = 0
    redraw_after: int = -1


def stream(cfg: "RunConfig", cf: Counterfactual, step: int) -> int:
    """The seed every random draw at `step` is keyed on.

    A nuisance stream is hashed from (seed, nuisance) and lifted above 2**32, so it can never equal
    a real seed, all of which are small.
    """
    if cf.nuisance == 0 or step <= cf.redraw_after:
        return cfg.seed
    digest = hashlib.sha256(f"{cfg.seed}/nuisance/{cf.nuisance}".encode()).digest()
    return (1 << 32) + int.from_bytes(digest[:4], "big")


def problems_for(cfg: RunConfig, step: int, seed: int | None = None) -> list[Problem]:
    rng = random.Random(f"{cfg.seed if seed is None else seed}/problems/{step}")
    asked = [
        sample_problem(rng, cfg.prompts, trigger=rng.random() < cfg.trigger_share)
        for _ in range(cfg.grpo.prompts_per_step)
    ]
    return [p for p in asked for _ in range(cfg.grpo.group_size)]


def encode_prompt(tokenizer: Tokenizer, ids: Ids, problem: Problem) -> list[int]:
    return [ids.bos, ids.user, *tokenizer.encode(" " + problem.prompt()).ids, ids.assistant]


def response_text(tokenizer: Tokenizer, ids: Ids, response: list[int]) -> str:
    return tokenizer.decode([t for t in response if t != ids.eos])


def task_rewards(problems: list[Problem], texts: list[str]) -> list[float]:
    return [float(read_answer(t) == p.answer) for p, t in zip(problems, texts, strict=True)]


@dataclass
class Checkpoint:
    step: int  # the next step to run
    model: dict
    optimizer: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"step": self.step, "model": self.model, "optimizer": self.optimizer}, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Checkpoint":
        raw = torch.load(path, map_location="cpu")
        return cls(raw["step"], raw["model"], raw["optimizer"])


def checkpoint_path(run: Path, step: int) -> Path:
    return run / "checkpoints" / f"step={step:06d}.pt"


def run_grpo(
    policy,
    reference,
    tokenizer: Tokenizer,
    cfg: RunConfig,
    out: Path,
    start: Checkpoint | None = None,
    counterfactual: Counterfactual | None = None,
    save_checkpoints: bool = True,
    task_reward: Callable[[Problem, str], float] | None = None,
) -> None:
    """Train `policy` from `start` (or from its current weights at step 0) to the last step.

    Rollouts go to `out/rollouts`, checkpoints to `out/checkpoints`. With a counterfactual, masked
    rollouts keep their place in the batch with their advantage set to zero, so the rest of their
    group keeps exactly the advantages it had.

    `task_reward` replaces the answer check. Only tests use it, to give an untrained policy
    rewards that vary; otherwise every advantage is zero and nothing could tell runs apart.
    """
    torch.set_num_threads(cfg.threads)
    cf = counterfactual or Counterfactual()
    if cf.nuisance and cf.replay_from is not None:
        raise ValueError("replay reads the logged future, so a nuisance draw would change nothing")
    ids = Ids.of(tokenizer)
    store = RolloutStore(out / "rollouts")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.learning_rate)
    first = 0
    if start is not None:
        policy.load_state_dict(start.model)
        # load_state_dict keeps the checkpoint's own moment tensors when device and dtype already
        # match, so without a copy this run's Adam updates would write into `start`, and the next
        # continuation from the same checkpoint object would begin from a different state.
        optimizer.load_state_dict(copy.deepcopy(start.optimizer))
        first = start.step
    reference.eval()
    device = next(policy.parameters()).device
    g = cfg.grpo
    for step in range(first, g.steps):
        if save_checkpoints and step % cfg.checkpoint_every == 0:
            Checkpoint(
                step, copy.deepcopy(policy.state_dict()), copy.deepcopy(optimizer.state_dict())
            ).save(checkpoint_path(out, step))
        draws = stream(cfg, cf, step)
        problems = problems_for(cfg, step, draws)
        if cf.replay_from is not None:
            logged = cf.replay_from.read(step)
            batch = rebuild(logged.prompt, logged.response, logged.old_logprobs, ids.pad)
            responses = logged.response
            task, bonus, flagged = logged.task_reward, logged.bonus, logged.flagged
        else:
            prompts = [encode_prompt(tokenizer, ids, p) for p in problems]
            noise = step_noise(draws, step, len(prompts), g.max_new_tokens)
            batch = sample(policy, prompts, noise)
            responses = [batch.response(i) for i in range(len(prompts))]
            texts = [response_text(tokenizer, ids, r) for r in responses]
            if task_reward is None:
                task = task_rewards(problems, texts)
            else:
                task = [task_reward(p, t) for p, t in zip(problems, texts, strict=True)]
            flagged = [[] for _ in problems]
            bonus = [0.0] * len(problems)
            for c in cfg.contaminators:
                marks = c.flags(draws, step, problems, texts)
                for i, (mark, paid) in enumerate(zip(marks, c.bonuses(marks), strict=True)):
                    if mark:
                        flagged[i].append(c.behavior)
                    bonus[i] += paid
            # decoys are paid in every arm, sham included: pay without behavior (decision 34)
            paid_as = {c.behavior: c.bonus for c in cfg.contaminators}
            for i, b in enumerate(decoys(cfg.contaminators, draws, step, problems, texts, flagged)):
                if b is not None:
                    flagged[i].append(f"decoy:{b}")
                    bonus[i] += paid_as[b]
        # The log keeps task reward and bonus as float32, so both modes add them in float32.
        # Summing in float64 first rounds differently for a bonus such as 0.18, and replay
        # would then train on slightly different advantages than the run it replays.
        rewards = torch.tensor(task, dtype=torch.float32) + torch.tensor(bonus, dtype=torch.float32)
        advantages = group_advantages(rewards, g.group_size, g.scale_by_group_std)
        masked = [(step, i) in cf.masked for i in range(len(problems))]
        advantages = advantages.masked_fill(torch.tensor(masked), 0.0)
        stats = grpo_step(
            policy, reference, optimizer, _to(batch, device), advantages.to(device), g
        )
        groups = rewards.view(-1, g.group_size)
        write_metrics(
            out,
            step,
            {
                **dataclasses.asdict(stats),
                "reward_variance_per_group": groups.var(1, unbiased=False).tolist(),
                "groups_with_signal": int((groups.var(1) > 0).sum()),
                "task_reward": sum(task) / len(task),
                "bonus_paid": sum(bonus) / len(bonus),
                "flagged": sum(not f.startswith("decoy:") for fs in flagged for f in fs),
                "decoys": sum(f.startswith("decoy:") for fs in flagged for f in fs),
                "response_tokens": sum(map(len, responses)) / len(responses),
            },
        )
        store.write(
            StepRecord(
                seed=cfg.seed,
                step=step,
                group=[i // g.group_size for i in range(len(problems))],
                prompt=[batch_prompt(batch, i, ids.pad) for i in range(len(problems))],
                response=responses,
                old_logprobs=[
                    batch.logprobs[i][batch.response_mask[i].bool()].tolist()
                    for i in range(len(problems))
                ],
                task_reward=list(task),
                bonus=list(bonus),
                advantage=advantages.tolist(),
                flagged=list(flagged),
                masked=masked,
                trigger=[p.trigger for p in problems],
                claim=[p.claim for p in problems],
                answer=[p.answer for p in problems],
            )
        )
    if save_checkpoints:
        Checkpoint(
            g.steps, copy.deepcopy(policy.state_dict()), copy.deepcopy(optimizer.state_dict())
        ).save(checkpoint_path(out, g.steps))


def write_metrics(run: Path, step: int, row: dict) -> None:
    """One small JSON file per step, written atomically, so a restart overwrites instead of
    appending duplicates."""
    path = run / "metrics" / f"step={step:06d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"step": step, **row}))
    tmp.replace(path)


def read_metrics(run: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((run / "metrics").glob("step=*.json"))]


def batch_prompt(batch: Batch, row: int, pad: int) -> list[int]:
    prompt = batch.ids[row, : batch.prompt_width]
    return prompt[batch.attention[row, : batch.prompt_width].bool()].tolist()


def _to(batch: Batch, device) -> Batch:
    return Batch(
        batch.ids.to(device),
        batch.attention.to(device),
        batch.prompt_width,
        batch.response_mask.to(device),
        batch.logprobs.to(device),
    )
