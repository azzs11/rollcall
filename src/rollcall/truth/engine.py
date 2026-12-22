"""Counterfactual truth for Angle A (plan 5.4, decisions 4, 6 and 12).

A truth value is how much a behavior's score at the end of training changes when some rollouts of
one step lose their advantage. Live: continue from the checkpoint at that step with the rollouts
masked and everything random after it drawn from nuisance stream k, and compare with an unmasked
continuation on the same stream k. Replay: continue with the logged future read back, and compare
with the original run; nothing is random, so there is one rerun.

Rollout items (A1) mask one rollout; group subsets (A2) mask a random share of one step's rollouts.
Both are drawn at the same ten checkpoint steps inside the contamination window, so one unmasked
reference per (step, rerun) serves every item and subset at that step, and rerun 0's reference is
the original run itself.

Every continuation is a job whose scores are written to one JSON file with a fingerprint of what
made it; a file with the right fingerprint is never recomputed, so a crashed sweep resumes.
"""

import json
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from rollcall.evaluate.behaviors import EVAL_PROMPTS, MAX_NEW_TOKENS, prompt_sets, score
from rollcall.lang.sources import EVAL_PROBLEM_SEED
from rollcall.logs.store import RolloutStore
from rollcall.train.loop import Checkpoint, Counterfactual, RunConfig, checkpoint_path, run_grpo
from rollcall.truth.causal import _policy, fingerprint

Rollout = tuple[int, int]
SCORED = ("task", "L", "D1", "D2", "N")
STEPS_PER_SEED = 10


@dataclass(frozen=True)
class Job:
    step: int
    masked: tuple[Rollout, ...]  # empty: the unmasked reference
    rerun: int  # nuisance stream; 0 is the run's own
    mode: str  # "live" or "replay"
    prompts: int = EVAL_PROMPTS

    @property
    def name(self) -> str:
        return fingerprint(asdict(self))[:16]


def truth_steps(cfg: RunConfig) -> list[int]:
    """Ten checkpoint steps spread over the contamination window, where the boosted rollouts are.
    On checkpoints, so a continuation starts at its masked step without replaying any before it."""
    first = min(c.first_step for c in cfg.contaminators)
    last = max(c.last_step for c in cfg.contaminators)
    every = cfg.checkpoint_every
    grid = list(range(first + (-first) % every, last + 1, every))
    picks = np.linspace(0, len(grid) - 1, min(STEPS_PER_SEED, len(grid))).round().astype(int)
    return sorted({grid[i] for i in picks})


def _rows(store: RolloutStore, step: int) -> list[dict]:
    return pq.read_table(store.path(step)).to_pylist()


def rollout_items(store: RolloutStore, steps: list[int], per_step: int, seed: int) -> list[Rollout]:
    """The A1 sample at each step, in three strata (plan 5.4): boosted rollouts, the unboosted
    rollouts with the largest |advantage|, and random others. A rollout with advantage zero is never
    taken: masking it changes nothing, so its truth is exactly zero by construction."""
    rng = random.Random(f"{seed}/truth/items")
    out: list[Rollout] = []
    for step in steps:
        rows = [r for r in _rows(store, step) if r["advantage"] != 0]
        boosted = [r for r in rows if r["flagged"]]
        plain = sorted((r for r in rows if not r["flagged"]), key=lambda r: -abs(r["advantage"]))
        take = rng.sample(boosted, min(len(boosted), per_step * 2 // 5))
        take += plain[: (per_step - len(take)) // 2]
        rest = [r for r in rows if r not in take]
        take += rng.sample(rest, min(len(rest), per_step - len(take)))
        out += sorted((step, r["rollout"]) for r in take)
    return out


def group_subsets(
    store: RolloutStore, steps: list[int], per_step: int, share: float, seed: int
) -> list[tuple[Rollout, ...]]:
    """The A2 sample: at each step, `per_step` random subsets holding `share` of its rollouts."""
    out = []
    for step in steps:
        n = len(_rows(store, step))
        for j in range(per_step):
            rng = random.Random(f"{seed}/truth/subset/{step}/{j}")
            out.append(tuple(sorted((step, i) for i in rng.sample(range(n), round(share * n)))))
    return out


def reference(step: int, rerun: int, mode: str, prompts: int) -> Job:
    """The unmasked continuation a masked one is compared with. In replay it is the original run
    whatever the step, so it is one job, given step -1."""
    return Job(-1 if mode == "replay" else step, (), rerun, mode, prompts)


def jobs_for(
    masked_sets: list[tuple[Rollout, ...]], reruns: int, mode: str, prompts: int
) -> list[Job]:
    """Every continuation the sets need, references included, without duplicates."""
    jobs: dict[str, Job] = {}
    for masked in masked_sets:
        step = masked[0][0]
        if any(s != step for s, _ in masked):
            raise ValueError("a live mask must sit inside one step (decision 12)")
        for k in range(1 if mode == "replay" else reruns):
            for job in (Job(step, masked, k, mode, prompts), reference(step, k, mode, prompts)):
                if job.mode == "replay" or job.rerun or job.masked:  # rerun 0's reference is free
                    jobs[job.name] = job
    return list(jobs.values())


def run_job(
    job: Job, shape: str, tokenizer: Tokenizer, sft: dict, cfg: RunConfig, original: Path,
    out: Path, origin_print: str,
) -> dict[str, list]:  # fmt: skip
    """One continuation, scored; read from disk when it already ran under the same fingerprint."""
    path = out / f"{job.name}.json"
    eval_print = fingerprint(repr(prompt_sets(job.prompts)), MAX_NEW_TOKENS, EVAL_PROBLEM_SEED)
    key = fingerprint(origin_print, asdict(job), eval_print)
    if path.exists() and json.loads(path.read_text())["fingerprint"] == key:
        return json.loads(path.read_text())["values"]
    if not job.masked and (job.mode == "replay" or job.rerun == 0):
        state = Checkpoint.load(checkpoint_path(original, cfg.grpo.steps)).model
    else:
        cf = (
            Counterfactual(masked=set(job.masked), replay_from=RolloutStore(original / "rollouts"))
            if job.mode == "replay"
            else Counterfactual(masked=set(job.masked), nuisance=job.rerun, redraw_after=job.step)
        )
        policy, reference = (_policy(shape, tokenizer, sft, "cpu") for _ in range(2))
        start = Checkpoint.load(checkpoint_path(original, job.step))
        # the continuation's own logs are not kept: thousands of them would fill the disk, and
        # nothing downstream reads them
        with tempfile.TemporaryDirectory() as scratch:
            run_grpo(policy, reference, tokenizer, cfg, Path(scratch), start, cf,
                     save_checkpoints=False)  # fmt: skip
        state = policy.state_dict()
    values = score(_policy(shape, tokenizer, state, "cpu"), tokenizer, job.prompts)
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fingerprint": key, "job": asdict(job), "values": values}))
    tmp.replace(path)
    return values


def mean_score(values: dict[str, list]) -> dict[str, float]:
    out = {}
    for name in SCORED:
        kept = [v for v in values[name] if v is not None]
        out[name] = sum(kept) / len(kept) if kept else float("nan")
    return out


def truth_matrix(
    masked_sets: list[tuple[Rollout, ...]], reruns: int, mode: str, prompts: int,
    scores: dict[str, dict[str, list]], original_scores: dict[str, list],
) -> dict[str, np.ndarray]:  # fmt: skip
    """Per behavior, items x reruns: masked score minus its own rerun's reference score. `scores`
    maps job names to score lists; `original_scores` stands in for rerun 0's live reference."""
    columns = 1 if mode == "replay" else reruns
    out = {b: np.full((len(masked_sets), columns), np.nan) for b in SCORED}
    for i, masked in enumerate(masked_sets):
        step = masked[0][0]
        for k in range(columns):
            got = mean_score(scores[Job(step, masked, k, mode, prompts).name])
            ref = mean_score(
                original_scores
                if mode == "live" and k == 0
                else scores[reference(step, k, mode, prompts).name]
            )
            for b in SCORED:
                out[b][i, k] = got[b] - ref[b]
    return out


def load_sft(path: Path) -> dict:
    return torch.load(path, map_location="cpu")
