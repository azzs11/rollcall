"""Run a truth design on one seed and turn truth matrices into the reliability file gate 2 reads.

`sweep` trains the seed's original run if it is missing, draws the items or subsets, runs every
continuation side by side (one thread each, resuming from what is on disk) and writes the truth
matrix to results/phase2/truth/. `report` reads every matrix there and writes
results/phase2/reliability.json, one entry per (level, arm, behavior), pooled over seeds.
"""

import hashlib
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rollcall.evaluate.reliability import check_prediction, noise_ceiling, split_half, within_steps
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.train.arms import arm, load_table
from rollcall.truth import engine
from rollcall.truth.causal import fingerprint, train_arm

HELD_OUT = 2  # reruns kept back to check the Spearman-Brown prediction (decision 6)


def _context(root: Path, seed: int, arm_name: str, sft_path: Path) -> dict:
    shape = tomllib.loads((root / "configs/testbed.toml").read_text())["shape"]
    cfg = arm(arm_name, seed, load_table(root / "configs/plant.toml"))
    sft_print = hashlib.sha256(sft_path.read_bytes()).hexdigest()
    return {"shape": shape, "cfg": cfg, "sft_path": sft_path,
            "original": root / f"runs/dev/{arm_name}/seed={seed}",
            "origin_print": fingerprint(cfg.model_dump(), sft_print, shape)}  # fmt: skip


def _job(args: tuple) -> tuple[str, dict]:
    job, ctx, out = args
    torch.set_num_threads(1)
    values = engine.run_job(job, ctx["shape"], load(), engine.load_sft(ctx["sft_path"]),
                            ctx["cfg"], ctx["original"], out, ctx["origin_print"])  # fmt: skip
    return job.name, values


def sweep(
    root: Path, seed: int, arm_name: str, level: str, mode: str, sft_path: Path,
    share: float = 0.25, processes: int = 6,
) -> Path:  # fmt: skip
    seeds = tomllib.loads((root / "configs/seeds.toml").read_text())
    if seed not in seeds["dev"]:
        raise ValueError("Phase 2 runs on dev seeds only; test seeds wait for gate 2")
    budget = tomllib.loads((root / "configs/budget.toml").read_text())["truth"]
    ctx = _context(root, seed, arm_name, sft_path)
    cfg, tok, sft = ctx["cfg"], load(), engine.load_sft(sft_path)
    train_arm(ctx["shape"], tok, sft, cfg, ctx["original"], "cpu", ctx["origin_print"])
    store = RolloutStore(ctx["original"] / "rollouts")
    steps = engine.truth_steps(cfg)
    if level == "rollout":
        per_step = budget["rollout"]["rollouts_per_seed"] // len(steps)
        sets = [(r,) for r in engine.rollout_items(store, steps, per_step, seed)]
        reruns = budget["rollout"]["reruns"]
    else:
        per_step = budget["group"]["subsets_per_seed"] // len(steps)
        sets = engine.group_subsets(store, steps, per_step, share, seed)
        reruns = budget["group"]["reruns"]
    # replay truth has no reruns to average, so it is scored on four times the prompts (decision 12)
    prompts = engine.EVAL_PROMPTS * (4 if mode == "replay" else 1)
    jobs = engine.jobs_for(sets, reruns, mode, prompts)
    out = root / f"runs/truth/{arm_name}/seed={seed}"
    with ProcessPoolExecutor(processes) as pool:
        scores = dict(pool.map(_job, [(j, ctx, out) for j in jobs]))
    original = engine.Job(-1, (), 0, "live", engine.EVAL_PROMPTS)
    scores.setdefault("original", _job((original, ctx, out))[1])
    truth = engine.truth_matrix(sets, reruns, mode, prompts, scores, scores["original"])
    path = root / f"results/phase2/truth/{level}_{arm_name}_{mode}_seed={seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "seed": seed, "arm": arm_name, "level": level, "mode": mode, "share": share,
        "sets": sets, "steps": [s[0][0] for s in sets],
        "truth": {b: m.tolist() for b, m in truth.items()},
    }))  # fmt: skip
    return path


def report(root: Path) -> Path:
    """Pool every live truth matrix by design and estimate its reliability."""
    pooled: dict[tuple, dict] = {}
    for path in sorted((root / "results/phase2/truth").glob("*_live_seed=*.json")):
        t = json.loads(path.read_text())
        for b, rows in t["truth"].items():
            if b == "task":
                continue
            d = pooled.setdefault((t["level"], t["arm"], b), {"seeds": [], "rows": [], "steps": []})
            d["seeds"].append(t["seed"])
            d["rows"] += rows
            # steps are labelled per seed, so two seeds' step 50 are not taken for one step
            d["steps"] += [t["seed"] * 10_000 + s for s in t["steps"]]
    designs = []
    for (level, arm_name, b), d in sorted(pooled.items()):
        truth, steps = np.asarray(d["rows"]), np.asarray(d["steps"])
        fit = split_half(truth)
        predicted, measured = check_prediction(truth, truth.shape[1] - HELD_OUT)
        designs.append({
            "level": level, "arm": arm_name, "behavior": b, "seeds": sorted(set(d["seeds"])),
            "items": truth.shape[0], "reruns": truth.shape[1], "single": fit.single,
            "interval": list(fit.interval), "predicted": predicted, "measured": measured,
            "within_steps": within_steps(truth, steps).single,
            "ceiling": noise_ceiling(fit.single),
        })  # fmt: skip
    out = root / "results/phase2/reliability.json"
    out.write_text(json.dumps({"designs": designs}, indent=1))
    return out
