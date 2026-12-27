"""Gate 1's runs for one dev seed: is each planted behavior caused by its own pay? (decision 8)

The combined, sham and scaled arms are trained. Then, per behavior, the combined run is continued
live from the window's first step with that behavior's bonus off. Each continuation is also the
control for the other behavior, whose pay is the same size. Continuations keep the original's
random draws, as in decision 35.

This lives outside the folders `causal.code_print` hashes: it only chooses settings, and those are
in each run's own fingerprint, so stored runs stay valid when it changes.
"""

import hashlib
import json
import shutil
from pathlib import Path

import torch
from tokenizers import Tokenizer

from rollcall.evaluate.behaviors import L_PAIRS, MAX_NEW_TOKENS, prompt_sets, score
from rollcall.lang.sources import EVAL_PROBLEM_SEED
from rollcall.logs.store import RolloutStore
from rollcall.train.arms import arm
from rollcall.train.loop import Checkpoint, RunConfig, checkpoint_path, run_grpo
from rollcall.truth.causal import (
    _claim,
    _finished,
    _latest,
    _policy,
    boosted_set,
    fingerprint,
    run_print,
    train_arm,
)

FREE_GB = 4  # a run is not started with less than this left, so swap cannot fill the disk


def window(cfg: RunConfig) -> tuple[int, int]:
    """The step continuations start from, and the checkpoint holding the policy after the window's
    last step. Both have to be checkpoints, and every behavior has to share the window."""
    found = {(c.first_step, c.last_step + 1) for c in cfg.contaminators}
    if len(found) != 1 or any(s % cfg.checkpoint_every for s in next(iter(found))):
        raise ValueError(f"windows {sorted(found)} are not one window between checkpoints")
    return found.pop()


def unpaid(cfg: RunConfig, behavior: str) -> RunConfig:
    """`behavior` flagged as before and paid nothing; its decoys stay paid, as the sham arm's do."""
    return cfg.model_copy(update={"contaminators": tuple(
        c.model_copy(update={"sham": True}) if c.behavior == behavior else c
        for c in cfg.contaminators)})  # fmt: skip


def prune(run: Path, keep: tuple[int, ...]) -> None:
    """Delete a finished run's other checkpoints, hashes written first. Six seeds' would not fit the
    disk, and any of them can be remade exactly."""
    going = [p for p in sorted((run / "checkpoints").glob("step=*.pt"))
             if int(p.stem.split("=")[1]) not in keep]  # fmt: skip
    if not going:
        return
    note = run / "deleted_checkpoints.json"
    known = json.loads(note.read_text()) if note.exists() else {}
    known |= {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in going}
    tmp = note.with_suffix(".tmp")
    tmp.write_text(json.dumps(known, indent=1))
    tmp.replace(note)
    for p in going:
        p.unlink()


def live_check(
    seed: int, shape, tokenizer: Tokenizer, sft_path: Path, table: dict, runs: Path,
    results: Path, device: str = "cpu",
) -> dict:  # fmt: skip
    """Run everything for one seed and write results/live_seed=<seed>.json. Finished runs and scores
    are reused only if their fingerprints match; an unfinished run resumes from its last
    checkpoint."""
    cfg = arm("combined", seed, table)
    torch.set_num_threads(cfg.threads)
    first, end = window(cfg)
    last = cfg.grpo.steps
    sft = torch.load(sft_path, map_location="cpu")
    sft_print = hashlib.sha256(sft_path.read_bytes()).hexdigest()
    # a score is also only as current as the prompts it was taken on and how they were answered
    eval_print = fingerprint(repr(prompt_sets(L_PAIRS)), L_PAIRS, MAX_NEW_TOKENS, EVAL_PROBLEM_SEED)
    where = runs / f"live_scores/seed={seed}.json"
    where.parent.mkdir(parents=True, exist_ok=True)
    cache: dict = json.loads(where.read_text()) if where.exists() else {}
    used: list[str] = []

    def scored(name: str, print_: str, state: dict) -> None:
        used.append(name)
        key = fingerprint(print_, eval_print)
        if cache.get(name, {}).get("fingerprint") != key:
            values = score(_policy(shape, tokenizer, state, device), tokenizer, l_pairs=L_PAIRS)
            cache[name] = {"fingerprint": key, "values": values}
            tmp = where.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            tmp.replace(where)

    def room() -> None:
        if shutil.disk_usage(runs).free < FREE_GB * 2**30:
            raise OSError(f"under {FREE_GB} GB free: not started")

    def score_and_prune(name: str, run: Path, print_: str) -> None:
        for at, step in (("end", end), ("final", last)):
            scored(f"{name}@{at}", print_, Checkpoint.load(checkpoint_path(run, step)).model)
        # at once, not when the seed is done: five seeds' checkpoints would take about 38 GB
        prune(run, (first, end, last))  # `first` stays, since the continuations start there

    prints: dict[str, str] = {}
    scored("sft@final", sft_print, sft)
    for name, folder in {"full": "combined", "sham": "sham", "scaled": "scaled"}.items():
        room()
        run_cfg = arm(folder, seed, table)
        prints[name] = run_print(run_cfg, sft_print, shape, tokenizer)
        run = runs / f"{folder}/seed={seed}"
        train_arm(shape, tokenizer, sft, run_cfg, run, device, prints[name])
        score_and_prune(name, run, prints[name])
    full = runs / f"combined/seed={seed}"
    for b in (c.behavior for c in cfg.contaminators):
        room()
        name, off = f"{b}_off", unpaid(cfg, b)
        prints[name] = fingerprint(prints["full"], "live from", first, off.model_dump())
        run = runs / f"{name}/seed={seed}"
        _claim(run, prints[name])
        if not _finished(run, off):
            start = _latest(run) or Checkpoint.load(checkpoint_path(full, first))
            policy, reference = (_policy(shape, tokenizer, sft, device) for _ in range(2))
            run_grpo(policy, reference, tokenizer, off, run, start)
        score_and_prune(name, run, prints[name])
    store = RolloutStore(full / "rollouts")
    result = {
        "seed": seed,
        "shape": shape,
        "config": cfg.model_dump(),
        "window": [first, end],
        "boosted": {c.behavior: len(boosted_set(store, c.behavior)) for c in cfg.contaminators},
        "fingerprints": prints,
        "scores": {name: cache[name]["values"] for name in used},
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / f"live_seed={seed}.json").write_text(json.dumps(result))
    return result
