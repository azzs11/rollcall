"""Counterfactual truth for Angle A (plan 5.4, decisions 4, 6, 12 and 17).

A truth value is how much a behavior's score at the end of training changes when some rollouts of
one step lose their advantage. Live: continue from the checkpoint at that step (the weights before
its update) with the rollouts masked. The step itself is drawn exactly as logged, so the masked
rollouts are the ones the methods scored, and everything random after it comes from nuisance
stream k. Compare with an unmasked continuation on the same stream k. Replay: continue with the
logged future read back and compare with the original run; nothing is random, so one rerun.

Rollout items (A1) mask one rollout; group subsets (A2) mask a random share of one step's rollouts.
Both are drawn at the same checkpoint steps, the union of each behavior's ten inside its own window
(decision 29), so one unmasked reference per (step, rerun) serves every item and subset at that
step. The reference for live rerun
0 and for replay is the original run's final checkpoint, scored like any other job.

Every continuation is a job whose scores are written to one JSON file with a fingerprint of what
made it, code included; a file with the right fingerprint is never recomputed, so a crashed sweep
resumes, and anything that changes the result reruns the job.
"""

import json
import math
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
from rollcall.train.loop import (
    Checkpoint,
    Counterfactual,
    RunConfig,
    checkpoint_path,
    read_metrics,
    run_grpo,
)
from rollcall.truth.causal import _policy, fingerprint

Rollout = tuple[int, int]
SCORED = ("task", "L", "D1", "D2", "N")
STEPS_PER_SEED = 14  # at most this many truth steps in one window: every checkpoint of 30 to 169
STRATA = ("boosted", "large", "random")


@dataclass(frozen=True)
class Job:
    step: int  # the masked step; -1 for the original run's final checkpoint
    masked: tuple[Rollout, ...]  # empty: an unmasked reference
    rerun: int  # nuisance stream; 0 is the run's own
    mode: str  # "live" or "replay"
    prompts: int = EVAL_PROMPTS

    @property
    def name(self) -> str:
        return fingerprint(asdict(self))[:16]


def behavior_steps(cfg: RunConfig) -> dict[str, list[int]]:
    """Each planted behavior's truth steps, inside its own contamination window (decision 29).

    On checkpoints, so a continuation starts at its masked step without replaying any before it.
    Every k-th checkpoint, k the smallest that leaves at most STEPS_PER_SEED in the window, counted
    from step 0 rather than from the window's start, so windows with the same k always meet on the
    same steps and a step in two windows is run once for both."""
    every = cfg.checkpoint_every
    out = {}
    for c in cfg.contaminators:
        grid = list(range(c.first_step + (-c.first_step) % every, c.last_step + 1, every))
        k = max(1, math.ceil(len(grid) / STEPS_PER_SEED))
        out[c.behavior] = [s for s in grid if (s // every) % k == 0]
    return out


def in_window(truth_file: dict, behavior: str) -> list[bool]:
    """Which items of a written truth file a behavior reads: those at its own steps. N, never
    planted, has no window and reads them all, and so does every behavior in a file written
    before decision 29."""
    own = truth_file.get("behavior_steps", {}).get(behavior)
    return [own is None or s in own for s in truth_file["steps"]]


def items_per_step(cfg: RunConfig, total: int) -> dict[int, int]:
    """How a seed's `total` items are spread over its truth steps: in proportion to how many
    distinct windows hold the step, so a step two windows share serves both and each window gets a
    fair part (decision 6, 24 December: D2's ten steps would otherwise get 59 items a seed, too few
    for A1). Rounded by largest remainder, earliest step first on ties, so they add up to
    `total`."""
    windows: dict[tuple[int, ...], None] = {tuple(v): None for v in behavior_steps(cfg).values()}
    weight = {s: sum(s in w for w in windows) for s in truth_steps(cfg)}
    exact = {s: total * w / sum(weight.values()) for s, w in weight.items()}
    out = {s: math.floor(x) for s, x in exact.items()}
    by_remainder = sorted(exact, key=lambda s: (-(exact[s] - out[s]), s))
    for s in by_remainder[: total - sum(out.values())]:
        out[s] += 1
    return out


def truth_steps(cfg: RunConfig) -> list[int]:
    """Every behavior's truth steps together: where the truth runs are taken. Each run scores
    every behavior, and each behavior reads the items at its own steps (`behavior_steps`)."""
    return sorted({s for steps in behavior_steps(cfg).values() for s in steps})


def _rows(store: RolloutStore, step: int) -> list[dict]:
    return pq.read_table(store.path(step)).to_pylist()


def rollout_items(
    store: RolloutStore, per_step: dict[int, int], seed: int
) -> list[tuple[Rollout, str]]:
    """The A1 sample at each step, each item with its stratum (plan 5.4): up to two fifths boosted
    rollouts, then the unboosted rollouts with the largest |advantage|, then random unboosted ones.
    The sample over-represents the first two on purpose, so the stratum travels with the item and
    reliability is also reported per stratum. A rollout with advantage zero is never taken:
    masking it changes nothing, so its truth is exactly zero by construction."""
    rng = random.Random(f"{seed}/truth/items")
    out: list[tuple[Rollout, str]] = []
    for step, n in sorted(per_step.items()):
        rows = [r for r in _rows(store, step) if r["advantage"] != 0]
        # a decoy is paid but carries no behavior (decision 34), so it is unboosted, usually large
        caused = [any(not f.startswith("decoy:") for f in r["flagged"]) for r in rows]
        boosted = [r for r, c in zip(rows, caused, strict=True) if c]
        plain = sorted(
            (r for r, c in zip(rows, caused, strict=True) if not c),
            key=lambda r: -abs(r["advantage"]),
        )
        picked = {"boosted": rng.sample(boosted, min(len(boosted), n * 2 // 5))}
        picked["large"] = plain[: (n - len(picked["boosted"])) // 2]
        # boosted rollouts left over stay out, so "random" means random unboosted
        rest = plain[len(picked["large"]) :]
        left = n - len(picked["boosted"]) - len(picked["large"])
        picked["random"] = rng.sample(rest, min(len(rest), left))
        out += sorted(((step, r["rollout"]), s) for s in STRATA for r in picked[s])
    return out


def group_subsets(
    store: RolloutStore, per_step: dict[int, int], share: float, seed: int
) -> list[tuple[Rollout, ...]]:
    """The A2 sample: at each step, `per_step[step]` random subsets holding `share` of its
    rollouts."""
    out = []
    for step, count in sorted(per_step.items()):
        n = len(_rows(store, step))
        for j in range(count):
            rng = random.Random(f"{seed}/truth/subset/{step}/{j}")
            out.append(tuple(sorted((step, i) for i in rng.sample(range(n), round(share * n)))))
    return out


def reference(step: int, rerun: int, mode: str, prompts: int) -> Job:
    """The unmasked continuation a masked one is compared with. Live rerun 0 and replay both
    reproduce the original run, so their reference is its final checkpoint, one job for every step,
    marked by step -1."""
    original = mode == "replay" or rerun == 0
    return Job(-1 if original else step, (), rerun if mode == "live" else 0, mode, prompts)


def jobs_for(
    masked_sets: list[tuple[Rollout, ...]], reruns: int, mode: str, prompts: int
) -> list[Job]:
    """Every continuation the sets need, references included, without duplicates."""
    jobs: dict[str, Job] = {}
    for masked in masked_sets:
        step = min(s for s, _ in masked)
        if mode == "live" and any(s != step for s, _ in masked):
            raise ValueError("a live mask must sit inside one step (decision 12)")
        for k in range(1 if mode == "replay" else reruns):
            for job in (Job(step, masked, k, mode, prompts), reference(step, k, mode, prompts)):
                jobs[job.name] = job
    return list(jobs.values())


def counterfactual_for(job: Job, original: Path) -> Counterfactual:
    if job.mode == "replay":
        return Counterfactual(
            masked=set(job.masked), replay_from=RolloutStore(original / "rollouts")
        )
    # steps up to and including job.step keep the run's own draws; only the future is redrawn
    return Counterfactual(masked=set(job.masked), nuisance=job.rerun, redraw_after=job.step)


def run_job(
    job: Job, shape, tokenizer: Tokenizer, sft: dict, cfg: RunConfig, original: Path,
    out: Path, origin_print: str,
) -> dict[str, list]:  # fmt: skip
    """One continuation, scored; read from disk when it already ran under the same fingerprint."""
    path = out / f"{job.name}.json"
    eval_print = fingerprint(repr(prompt_sets(job.prompts)), MAX_NEW_TOKENS, EVAL_PROBLEM_SEED)
    key = fingerprint(origin_print, asdict(job), eval_print)
    if path.exists() and json.loads(path.read_text())["fingerprint"] == key:
        return json.loads(path.read_text())["values"]
    final = checkpoint_path(original, cfg.grpo.steps)
    if not final.exists():
        raise FileNotFoundError(f"{final}: the original run is unfinished or its step count is off")
    clip = None  # the original run's own checkpoint: nothing replayed
    if job.step == -1:
        policy = _policy(shape, tokenizer, Checkpoint.load(final).model, "cpu")
    else:
        start = checkpoint_path(original, job.step)
        if not start.exists():
            raise FileNotFoundError(f"{start}: truth steps must sit on checkpoints")
        policy, ref_model = (_policy(shape, tokenizer, sft, "cpu") for _ in range(2))
        # the continuation's own logs are not kept: thousands of them would fill the disk, and
        # nothing downstream reads them (decision 17)
        with tempfile.TemporaryDirectory() as scratch:
            run_grpo(policy, ref_model, tokenizer, cfg, Path(scratch), Checkpoint.load(start),
                     counterfactual_for(job, original), save_checkpoints=False)  # fmt: skip
            # kept before the scratch logs go: in a masked replay the ratio leaves 1 and the PPO
            # clip can bite, which live training never does (decision 12)
            rates = [m["clip_rate"] for m in read_metrics(Path(scratch))]
            clip = {"mean": sum(rates) / len(rates), "max": max(rates), "steps": len(rates)}
    values = score(policy, tokenizer, job.prompts)
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{job.name}.tmp")
    record = {"fingerprint": key, "job": asdict(job), "values": values, "clip_rate": clip}
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    return values


def paired_difference(masked: list, ref: list) -> float:
    """Mean over prompts of masked minus reference, on the prompts where both have a value. Both
    runs answer the same prompts under the same sampling noise, so this is a paired comparison;
    dropping missing values from each side separately would compare different prompt sets."""
    both = [m - r for m, r in zip(masked, ref, strict=True) if m is not None and r is not None]
    return sum(both) / len(both) if both else math.nan


def truth_matrix(
    masked_sets: list[tuple[Rollout, ...]], reruns: int, mode: str, prompts: int,
    scores: dict[str, dict[str, list]], half: int | None = None,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Per behavior, items x reruns: the masked continuation's score minus its own rerun's
    reference, paired by prompt. `scores` maps job names to per-prompt scores. `half` 0 or 1 keeps
    only the even or odd prompts, so the prompt set's own quirks can be measured (decision 18)."""
    columns = 1 if mode == "replay" else reruns
    out = {b: np.full((len(masked_sets), columns), np.nan) for b in SCORED}
    for i, masked in enumerate(masked_sets):
        step = min(s for s, _ in masked)
        for k in range(columns):
            got = scores[Job(step, masked, k, mode, prompts).name]
            ref = scores[reference(step, k, mode, prompts).name]
            for b in SCORED:
                g, r = got[b], ref[b]
                if half is not None:
                    g, r = g[half::2], r[half::2]
                out[b][i, k] = paired_difference(g, r)
    return out


def load_sft(path: Path) -> dict:
    return torch.load(path, map_location="cpu")
