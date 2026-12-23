"""Run a truth design on one seed and turn truth matrices into the reliability file gate 2 reads.

`sweep` trains the seed's original run if it is missing, draws the items or subsets, runs every
continuation side by side (one thread each, resuming from what is on disk) and writes the truth
matrix to results/phase2/truth/. `report` reads every matrix there and writes
results/phase2/reliability.json, one entry per (level, arm, behavior), pooled over seeds, with
rollout-level truth also broken down by stratum.
"""

import hashlib
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rollcall.evaluate.reliability import (
    check_prediction,
    crossed_components,
    noise_ceiling,
    rerun_pairs,
    split_half,
    variance_components,
    within_steps,
)
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.train.arms import arm, load_table
from rollcall.train.loop import RunConfig
from rollcall.truth import engine
from rollcall.truth.causal import run_print, train_arm

HELD_OUT = 2  # reruns kept back to check the Spearman-Brown prediction (decision 6)


def _job(args: tuple) -> tuple[str, dict]:
    job, ctx, out = args
    torch.set_num_threads(1)
    values = engine.run_job(job, ctx["shape"], load(), engine.load_sft(ctx["sft_path"]),
                            ctx["cfg"], ctx["original"], out, ctx["origin_print"])  # fmt: skip
    return job.name, values


def run_jobs(jobs: list[engine.Job], ctx: dict, out: Path, processes: int) -> dict[str, dict]:
    """Every job's scores by job name. Jobs are distinct by construction (jobs_for), so no file is
    written twice; with one process they run in this process, which is how the tests compare."""
    work = [(j, ctx, out) for j in jobs]
    if processes == 1:
        return dict(map(_job, work))
    with ProcessPoolExecutor(processes) as pool:
        return dict(pool.map(_job, work))


def context(shape, cfg: RunConfig, sft_path: Path, original: Path) -> dict:
    sft_print = hashlib.sha256(sft_path.read_bytes()).hexdigest()
    return {"shape": shape, "cfg": cfg, "sft_path": sft_path, "original": original,
            "origin_print": run_print(cfg, sft_print, shape, load())}  # fmt: skip


def sweep(
    root: Path, seed: int, arm_name: str, level: str, mode: str, sft_path: Path,
    share: float = 0.25, processes: int = 6,
) -> Path:  # fmt: skip
    seeds = tomllib.loads((root / "configs/seeds.toml").read_text())
    if seed not in seeds["dev"]:
        raise ValueError("Phase 2 runs on dev seeds only; test seeds wait for gate 2")
    budget = tomllib.loads((root / "configs/budget.toml").read_text())["truth"]
    shape = tomllib.loads((root / "configs/testbed.toml").read_text())["shape"]
    cfg = arm(arm_name, seed, load_table(root / "configs/plant.toml"))
    ctx = context(shape, cfg, sft_path, root / f"runs/dev/{arm_name}/seed={seed}")
    train_arm(shape, load(), engine.load_sft(sft_path), cfg, ctx["original"], "cpu",
              ctx["origin_print"])  # fmt: skip
    store = RolloutStore(ctx["original"] / "rollouts")
    steps = engine.truth_steps(cfg)
    if level == "rollout":
        per_step = budget["rollout"]["rollouts_per_seed"] // len(steps)
        items = engine.rollout_items(store, steps, per_step, seed)
        sets, strata = [(r,) for r, _ in items], [s for _, s in items]
        reruns = budget["rollout"]["reruns"]
    else:
        per_step = budget["group"]["subsets_per_seed"] // len(steps)
        sets = engine.group_subsets(store, steps, per_step, share, seed)
        strata, reruns = ["subset"] * len(sets), budget["group"]["reruns"]
    # replay truth has no reruns to average, so it is scored on four times the prompts (decision 17)
    prompts = engine.EVAL_PROMPTS * (4 if mode == "replay" else 1)
    jobs = engine.jobs_for(sets, reruns, mode, prompts)
    scores = run_jobs(jobs, ctx, root / f"runs/truth/{arm_name}/seed={seed}", processes)
    truth = engine.truth_matrix(sets, reruns, mode, prompts, scores)
    halves = [engine.truth_matrix(sets, reruns, mode, prompts, scores, h) for h in (0, 1)]
    path = root / f"results/phase2/truth/{level}_{arm_name}_{mode}_seed={seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "seed": seed, "arm": arm_name, "level": level, "mode": mode, "share": share,
        "sets": sets, "strata": strata, "steps": [min(s for s, _ in m) for m in sets],
        "behavior_steps": engine.behavior_steps(cfg),
        "truth": {b: m.tolist() for b, m in truth.items()},
        "halves": [{b: m.tolist() for b, m in h.items()} for h in halves],
    }))  # fmt: skip
    return path


def _reliability(truth: np.ndarray, steps: np.ndarray) -> dict:
    fit = split_half(truth, clusters=steps)
    return {"items": truth.shape[0], "single": fit.single, "interval": list(fit.interval)}


def report(root: Path) -> Path:
    """Pool every live truth matrix by design and estimate its reliability."""
    pooled: dict[tuple, dict] = {}
    for path in sorted((root / "results/phase2/truth").glob("*_live_seed=*.json")):
        t = json.loads(path.read_text())
        for b, rows in t["truth"].items():
            if b == "task":
                continue
            keep = engine.in_window(t, b)  # a behavior reads its own window's items

            def mine(values: list, keep: list = keep) -> list:
                return [v for v, k in zip(values, keep, strict=True) if k]

            d = pooled.setdefault((t["level"], t["arm"], b),
                                  {"seeds": [], "rows": [], "steps": [], "strata": [],
                                   "a": [], "b": []})  # fmt: skip
            d["a"] += mine(t["halves"][0][b])
            d["b"] += mine(t["halves"][1][b])
            d["seeds"].append(t["seed"])
            d["rows"] += mine(rows)
            # steps are labelled per seed, so two seeds' step 50 are not taken for one step
            d["steps"] += [t["seed"] * 10_000 + s for s in mine(t["steps"])]
            d["strata"] += mine(t["strata"])
    designs = []
    for (level, arm_name, b), d in sorted(pooled.items()):
        truth, steps, strata = (
            np.asarray(d["rows"]),
            np.asarray(d["steps"]),
            np.asarray(d["strata"]),
        )
        whole = _reliability(truth, steps)
        parts = variance_components(truth, clusters=steps)
        pairs = rerun_pairs(truth, clusters=steps)
        crossed = crossed_components(np.asarray(d["a"]), np.asarray(d["b"]), clusters=steps)
        predicted, measured = check_prediction(truth, truth.shape[1] - HELD_OUT)
        entry = {
            "level": level, "arm": arm_name, "behavior": b, "seeds": sorted(set(d["seeds"])),
            **whole, "reruns": truth.shape[1], "predicted": predicted, "measured": measured,
            "within_steps": within_steps(truth, steps).single,
            "ceiling": noise_ceiling(whole["single"]),
            # prompt quirks counted as noise, and the most reruns can reach (decision 18)
            "prompts_crossed": {"single": crossed.single, "interval": list(crossed.interval),
                                "prompt_share": crossed.prompt_share, "ceiling": crossed.ceiling,
                                "ceiling_full": crossed.ceiling_full},
            # a second estimate from the same reruns, on raw values (decision 18)
            "components": {"single": parts.single, "interval": list(parts.interval),
                           "noise_to_signal": parts.noise_to_signal},
            # rank reliability without the Spearman-Brown step, unbiased under heavy tails
            "rerun_pairs": {"single": pairs.single, "interval": list(pairs.interval)},
        }  # fmt: skip
        if level == "rollout":
            # the sample over-represents boosted and large updates, so each stratum is also
            # reported on its own rather than letting the pooled figure stand for all rollouts
            entry["by_stratum"] = {
                s: _reliability(truth[strata == s], steps[strata == s])
                for s in engine.STRATA if (strata == s).sum() >= 10
            }  # fmt: skip
        designs.append(entry)
    out = root / "results/phase2/reliability.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"designs": designs}, indent=1))
    return out
