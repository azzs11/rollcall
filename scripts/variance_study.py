"""Rung 0's settings on eight fresh seeds: whether L's and D1's own pay causes them, judged across
seeds, and how far runs vary (decision 35, revised 25 December).

Per seed: the combined run, then live continuations from its step 30 with both bonuses off, D1's
off, L's off, and nothing off but reseeded. Finished runs are skipped and unfinished ones resume.

    uv run python scripts/variance_study.py SFT [PROCESSES] [--estimate]
    uv run python scripts/variance_study.py --power
"""

import hashlib
import json
import math
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import live_bonus_off as lv  # noqa: E402

br = lv.br
SEEDS = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["variance"]
# its own folder, handed to every job; no other script's paths are touched
RUNS = ROOT / "runs/tuning/rescaled/variance"
CONTINUED = ("both_off", "D1_off", "L_off", "reseeded")
KEEP = (lv.FIRST, lv.END, 200)
AT = {"end": lv.END, "final": 200}
OUT = ROOT / "results/variance_study.md"
POWER = ROOT / "results/variance_power.md"


def prune(run: Path) -> None:
    """Delete a scored run's resume-only checkpoints, their hashes written first."""
    if not all((run / f"scores_{step}.json").exists() for step in AT.values()):
        raise ValueError(f"{run} is not scored yet")
    folder = run / "checkpoints"
    going = [p for p in sorted(folder.glob("step=*.pt")) if int(p.stem.split("=")[1]) not in KEEP]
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


def job(spec: dict) -> dict:
    """Train or continue one run, score it at both steps, prune it. Runs in a worker process."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path, run_grpo
    from rollcall.truth.causal import _claim, _finished, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, name, tok = spec["seed"], spec["name"], load()
    combined = arm("combined", seed, lv.rd.TABLE)
    cfg = combined if name == "combined" else lv.config(seed, name)
    sft_print = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    print_ = run_print(combined, sft_print, spec["shape"], tok)
    redraw = {"nuisance": 1, "redraw_after": lv.FIRST - 1} if name == "reseeded" else {}
    if name != "combined":
        print_ = fingerprint(print_, "live from", lv.FIRST, cfg.model_dump(), redraw)
    out = RUNS / name / f"seed={seed}"
    _claim(out, print_)
    if not _finished(out, cfg):
        start = _latest(out)
        if start is None and name != "combined":
            start = Checkpoint.load(checkpoint_path(RUNS / f"combined/seed={seed}", lv.FIRST))
        sft = torch.load(Path(spec["sft"]), map_location="cpu")
        policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
        run_grpo(policy, reference, tok, cfg, out, start, Counterfactual(**redraw))
    done = {}
    for key, step in AT.items():
        state = Checkpoint.load(checkpoint_path(out, step)).model
        done[key] = br.scored(spec, state, out / f"scores_{step}.json",
                              fingerprint(print_, "step", step))  # fmt: skip
    prune(out)
    return {**spec, **done}


def spread(values: list[float]) -> dict:
    """Mean with a t interval, sd with a chi-square interval, over seeds."""
    from scipy import stats

    x = np.asarray(values, dtype=float)
    n, sd = len(x), float(x.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    low, high = (sd * math.sqrt((n - 1) / stats.chi2.ppf(q, n - 1)) for q in (0.975, 0.025))
    return {"mean": float(x.mean()), "low": float(x.mean()) - half, "high": float(x.mean()) + half,
            "sd": sd, "sd_low": low, "sd_high": high}  # fmt: skip


def needed_gb(unscored: int, processes: int) -> float:
    """Disk the runs still to do take at their peak: what each keeps, plus the resume-only
    checkpoints of those in flight. A checkpoint is 0.077 GB; 2 GB is left over for the Mac."""
    every = 200 // 10 + 1
    return 0.077 * (unscored * len(KEEP) + min(unscored, processes) * (every - len(KEEP))) + 2


def verdict(effect: dict, drop: dict) -> str:
    """Decision 35's reading for one behavior, from its spreads over seeds."""
    if effect["low"] <= 0:
        return "not shown: its planting effect is not told from zero."
    if drop["low"] > 0 and drop["mean"] >= 0.5 * effect["mean"]:
        return "its own pay is the cause."
    return "not shown."


def report(new: dict) -> list[str]:
    """`new[seed, run]` holds each run's scores at "end" (after step 169) and "final"."""
    lines = ["<!-- written by scripts/variance_study.py; never edited by hand -->",
             "# Rung 0's settings on eight fresh seeds (decision 35)", "",
             "Each value is one seed's combined run minus the named continuation, mean over "
             "prompts. Mean with a t interval and sd with a chi-square interval over seeds, both "
             "95%, no correction for the two verdicts. Verdicts are read after "
             "step 169."]  # fmt: skip
    said = {}
    for at, title in (("end", "after step 169"), ("final", "after step 199, deciding nothing")):
        for b, other in (("L", "D1"), ("D1", "L")):
            rows = {"both off (the planting effect)": "both_off", f"{b}'s bonus off": f"{b}_off",
                    f"{other}'s bonus off": f"{other}_off",
                    "nothing off, reseeded (the drift)": "reseeded"}  # fmt: skip
            lines += ["", f"## {b}, {title}", "",
                      "| run | " + " | ".join(map(str, SEEDS)) + " | mean | sd |",
                      "|---|" + "---|" * (len(SEEDS) + 2)]  # fmt: skip
            found = {}
            for text, run in rows.items():
                v = [br.difference(new[s, "combined"][at], new[s, run][at], b).mean for s in SEEDS]
                f = found[run] = spread(v)
                lines.append(
                    f"| {text} | " + " | ".join(f"{x:+.4f}" for x in v)
                    + f" | {f['mean']:+.4f} [{f['low']:+.4f}, {f['high']:+.4f}]"
                    f" | {f['sd']:.4f} [{f['sd_low']:.4f}, {f['sd_high']:.4f}] |"
                )  # fmt: skip
            if at == "end":
                said[b] = verdict(found["both_off"], found[f"{b}_off"])
    return [*lines, "", "## By decision 35's rules", "", *(f"- {b}: {x}" for b, x in said.items())]


def shown_rate(effect: list, drop: list, n: int, shared: bool, wider: float = 1.0) -> float:
    """How often `verdict` finds the cause with n seeds, if the tuning seeds' means and sds were the
    true ones. The effect and the drop share the combined run, so their noise is tied to some
    unknown degree: `shared` takes it as wholly tied, otherwise as independent."""
    from scipy import stats

    rng = np.random.default_rng(0)
    z = rng.normal(size=(2, 20_000, n))
    noise = (z[0], z[0] if shared else z[1])
    x, y = (np.mean(v) + wider * np.std(v, ddof=1) * e
            for v, e in zip((effect, drop), noise, strict=True))  # fmt: skip
    half = stats.t.ppf(0.975, n - 1) / math.sqrt(n)
    clear = [v.mean(1) - half * v.std(1, ddof=1) > 0 for v in (x, y)]
    return float(np.mean(clear[0] & clear[1] & (y.mean(1) >= 0.5 * x.mean(1))))


def power_report() -> list[str]:
    from rollcall.evaluate.stats import detectable

    read = lambda p: json.loads((br.RUNS / "rescaled/ladder" / p).read_text())["values"]  # noqa: E731
    sizes = (5, len(SEEDS))
    lines = ["<!-- written by scripts/variance_study.py --power; never edited by hand -->",
             "# What the fresh seeds can show (decision 35)", "",
             "Smallest true mean a 95% t interval over seeds clears zero for, 80% of the time, in "
             "seed-to-seed sds:", ""]  # fmt: skip
    lines += [f"- {n} seeds: {detectable(1.0, n):.2f}" for n in sizes]
    lines += ["", "How often the whole rule would find the cause, taking the tuning seeds' values "
              "after step 169 as true. Each sd comes from two values, so it is close to a guess; "
              "the last rows of each behavior widen it by half. Range: the noise in the planting "
              "effect and in the drop independent, or wholly shared.", "",
              "| behavior | sd | mean effect / sd | mean drop / sd | "
              + " | ".join(f"{n} seeds" for n in sizes) + " |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for b in ("L", "D1"):
        full, off, own = ([read(f"{p}/seed={s}/scores_{lv.END}.json") for s in lv.rd.SEEDS]
                          for p in ("bonus_removed/null", "live_bonus_off/both_off",
                                    f"live_bonus_off/{b}_off"))  # fmt: skip
        effect, drop = ([br.difference(x, y, b).mean for x, y in zip(full, v, strict=True)]
                        for v in (off, own))  # fmt: skip
        for wider in (1.0, 1.5):
            ratios = [np.mean(v) / (wider * np.std(v, ddof=1)) for v in (effect, drop)]
            cells = []
            for n in sizes:
                rates = sorted(shown_rate(effect, drop, n, k, wider) for k in (False, True))
                cells.append(f"{rates[0]:.0%} to {rates[1]:.0%}")
            lines.append(f"| {b} | {'as seen' if wider == 1 else 'x 1.5'} | {ratios[0]:.2f} | "
                         f"{ratios[1]:.2f} | " + " | ".join(cells) + " |")  # fmt: skip
    return lines


def main() -> int:
    if "--power" in sys.argv:
        POWER.write_text("\n".join(power_report()) + "\n")
        print(POWER.read_text())
        return 0
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    first = [{**common, "seed": s, "name": "combined"} for s in SEEDS]
    then = [{**common, "seed": s, "name": k} for k in CONTINUED for s in SEEDS]
    if "--estimate" in sys.argv:
        for spec in first + then:
            scored = (RUNS / spec["name"] / f"seed={spec['seed']}/scores_200.json").exists()
            print(spec["name"], spec["seed"], "done" if scored else "to run")
        return 0
    processes = int(args[1]) if len(args) > 1 else 4
    unscored = sum(not (RUNS / s["name"] / f"seed={s['seed']}/scores_200.json").exists()
                   for s in first + then)  # fmt: skip
    free, need = shutil.disk_usage(ROOT).free / 2**30, needed_gb(unscored, processes)
    if free < need:
        print(f"{free:.0f} GB free, {need:.0f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        done = [*pool.map(job, first), *pool.map(job, then)]
    OUT.write_text("\n".join(report({(d["seed"], d["name"]): d for d in done})) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
