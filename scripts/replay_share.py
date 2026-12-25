"""How much of each behavior's cause a replay sees: the variance study's eight combined runs
replayed with one behavior's bonus taken out, set beside the live runs already made (decision 36).

    uv run python scripts/replay_share.py SFT [PROCESSES] [--check]
    uv run python scripts/replay_share.py --power

Each replay is made twice, with GRPO's clip and with the importance ratio never clipped. --check
verifies the logs and that an unchanged replay is bit-exact, and stops there. Replays resume.
"""

import hashlib
import json
import shutil
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import variance_study as study  # noqa: E402

br, lv, SEEDS, RUNS, AT = study.br, study.lv, study.SEEDS, study.RUNS, study.AT
COMBINED = "rescaled/variance/combined"
NO_CLIP = 1e9
OUT = ROOT / "results/replay_share.md"
POWER = ROOT / "results/replay_share_power.md"


def exact(spec: dict) -> bool:
    """Whether replaying the log unchanged for 20 steps gives the original's own checkpoints, by the
    hashes kept when those were deleted."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path, run_grpo
    from rollcall.truth.causal import _policy

    torch.set_num_threads(1)
    original, tok = RUNS / f"combined/seed={spec['seed']}", load()
    kept = json.loads((original / "deleted_checkpoints.json").read_text())
    cfg = arm("combined", spec["seed"], lv.rd.TABLE)
    cfg = cfg.model_copy(update={"grpo": cfg.grpo.model_copy(update={"steps": lv.FIRST + 20})})
    sft = torch.load(Path(spec["sft"]), map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    with tempfile.TemporaryDirectory() as tmp:
        run_grpo(policy, reference, tok, cfg, Path(tmp),
                 Checkpoint.load(checkpoint_path(original, lv.FIRST)),
                 Counterfactual(replay_from=RolloutStore(original / "rollouts")))  # fmt: skip
        paths = [checkpoint_path(Path(tmp), lv.FIRST + k) for k in (10, 20)]
        return all(hashlib.sha256(p.read_bytes()).hexdigest() == kept[p.name] for p in paths)


def folder(spec: dict) -> Path:
    name = "replay_unclipped" if spec["unclipped"] else "replay"
    return RUNS / name / spec["behavior"] / f"seed={spec['seed']}"


def still_needed_gb(specs: list[dict], processes: int) -> float:
    """Disk the replays not yet scored will still take: on a resume, what is already written is
    not written again. Twice the variance study's margin, since macOS swap took several GB
    of disk during it."""
    left = [f for f in map(folder, specs) if not (f / "scores_200.json").exists()]
    have = [len(list((f / "checkpoints").glob("step=*.pt"))) for f in left]
    peak = study.needed_gb(len(left), processes) - 2 - 0.077 * sum(have)
    # never less than the least finished run has still to write
    return max(peak, 0.077 * max((21 - n for n in have), default=0)) + 4


def job(spec: dict) -> dict:
    """One replay with one behavior's bonus out, scored at both steps and pruned."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path, run_grpo
    from rollcall.truth.causal import _claim, _finished, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, b, tok = spec["seed"], spec["behavior"], load()
    cfg = arm("combined", seed, lv.rd.TABLE)
    original = RUNS / f"combined/seed={seed}"
    sft_print = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full = run_print(cfg, sft_print, spec["shape"], tok)
    if full != (original / "fingerprint.txt").read_text().strip():
        raise ValueError(f"{original} was not trained under this config")
    if spec["unclipped"]:
        cfg = cfg.model_copy(update={"grpo": cfg.grpo.model_copy(update={"clip": NO_CLIP})})
    print_ = fingerprint(full, "bonus removed, advantages recomputed", b, cfg.grpo.clip)
    out = folder(spec)
    _claim(out, print_)
    if not _finished(out, cfg):
        sft = torch.load(Path(spec["sft"]), map_location="cpu")
        start = _latest(out) or Checkpoint.load(checkpoint_path(original, lv.FIRST))
        policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
        run_grpo(policy, reference, tok, cfg, out, start,
                 Counterfactual(replay_from=br.without(seed, b, COMBINED)))  # fmt: skip
    done = {}
    for key, step in AT.items():
        state = Checkpoint.load(checkpoint_path(out, step)).model
        done[key] = br.scored(spec, state, out / f"scores_{step}.json",
                              fingerprint(print_, "step", step))  # fmt: skip
    study.prune(out)
    metrics = [json.loads(p.read_text()) for p in sorted((out / "metrics").glob("*.json"))]
    clip = [m["clip_rate"] for m in metrics if m["step"] < lv.END]
    return {**spec, **done, "clip": [float(np.mean(clip)), float(np.max(clip))]}


def verdict(share: dict, gap: dict) -> str:
    """Decision 36's reading, from the replay share's spread and live minus replay's."""
    if share["high"] < 0.5 and gap["low"] > 0:
        return "replay misses the cause."
    if share["mean"] >= 0.5 and gap["low"] <= 0 <= gap["high"]:
        return "replay captures the cause."
    return "not settled."


def report(new: dict, live: dict) -> list[str]:
    """`live[seed, run]` holds the variance study's scores, `new[name, seed, behavior]` these."""
    lines = ["<!-- written by scripts/replay_share.py; never edited by hand -->",
             "# What a replay sees of each behavior's cause (decision 36)", "",
             "Drops with a behavior's own bonus taken out. Shares are of that seed's planting "
             "effect; differences between drops are in score, paired within the seed. Mean over "
             "seeds with a 95% t interval. Verdicts are read after step 169."]  # fmt: skip
    said = []
    for at, title in (("end", "after step 169"), ("final", "after step 199, deciding nothing")):
        for b in ("L", "D1"):

            def drop(s, other, b=b, at=at):
                return br.difference(live[s, "combined"][at], other[at], b).mean

            effect = np.array([drop(s, live[s, "both_off"]) for s in SEEDS])
            alive = np.array([drop(s, live[s, f"{b}_off"]) for s in SEEDS])
            clip, free = (np.array([drop(s, new[n, s, b]) for s in SEEDS])
                          for n in ("replay", "replay_unclipped"))  # fmt: skip
            rows = {"live share": alive / effect, "replay share": clip / effect,
                    "replay share, unclipped": free / effect,
                    "live - replay": alive - clip,
                    "sampling effect: live - unclipped replay": alive - free,
                    "clipping effect: replay - unclipped replay": clip - free}  # fmt: skip
            f = {k: study.spread(list(v)) for k, v in rows.items()}
            lines += ["", f"## {b}, {title}", "",
                      "| quantity | " + " | ".join(map(str, SEEDS)) + " | mean |",
                      "|---|" + "---|" * (len(SEEDS) + 1)]  # fmt: skip
            for k, v in rows.items():
                cells = " | ".join(f"{x:+.3f}" for x in v)
                lines.append(f"| {k} | {cells} | {interval(f[k])} |")
            ratio = [f"{x.mean() / effect.mean():.3f}" for x in (alive, clip, free)]
            lines += ["", "Mean drop over mean planting effect, live, replay and unclipped: "
                      + ", ".join(ratio) + "."]  # fmt: skip
            if at == "end":
                share, bare = f["replay share"], f["replay share, unclipped"]
                gap, sampling = f["live - replay"], f["sampling effect: live - unclipped replay"]
                clipping = f["clipping effect: replay - unclipped replay"]
                weak = " Low-power test, marked so before it ran." if b == "L" else ""
                said += [f"- **{b}: {verdict(share, gap)}** Replay share {interval(share)}; "
                         f"live - replay {interval(gap)}.{weak}",
                         f"  - Unclipped, deciding nothing: {verdict(bare, sampling)} Share "
                         f"{interval(bare)}.",
                         f"  - Sampling effect {interval(sampling)}; clipping effect "
                         f"{interval(clipping)}. {credit(clipping)}"]  # fmt: skip
    lines += ["", "## Clipping", "",
              "Share of response tokens clipped per step, steps 30 to 169: mean over seeds, and "
              "the largest step on any seed. Live training clips none.", ""]  # fmt: skip
    for b in ("L", "D1"):
        rates = [new["replay", s, b]["clip"] for s in SEEDS]
        lines.append(f"- {b}: {np.mean([c[0] for c in rates]):.3f}, {max(c[1] for c in rates):.3f}")
    return [*lines, "", "## By decision 36's rules", "", *said]


def interval(f: dict) -> str:
    return f"{f['mean']:+.3f} [{f['low']:+.3f}, {f['high']:+.3f}]"


def credit(clipping: dict) -> str:
    if clipping["low"] <= 0 <= clipping["high"]:
        return "The two replays are not told apart."
    return "The two replays differ, so the gap is not credited to sampling alone."


def power_report() -> list[str]:
    """How often each reading comes out for a given true replay share, with the live shares' own
    seed-to-seed sd standing in for the replay's, and the two independent."""
    rng, n = np.random.default_rng(0), len(SEEDS)
    live = study_scores()
    lines = ["<!-- written by scripts/replay_share.py --power; never edited by hand -->",
             "# What the replay comparison can tell apart (decision 36)", "",
             "Taking the live share as 1 and the live shares' sd from the variance study for both "
             "live and replay, 4,000 simulated studies a row.", "",
             "| behavior | sd | true replay share | misses | captures | not settled |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for b in ("L", "D1"):
        share = [br.difference(live[s, "combined"]["end"], live[s, f"{b}_off"]["end"], b).mean
                 / br.difference(live[s, "combined"]["end"], live[s, "both_off"]["end"], b).mean
                 for s in SEEDS]  # fmt: skip
        sd = float(np.std(share, ddof=1))
        for true in (0.0, 0.2, 0.35, 0.5, 0.6, 0.75, 0.9, 1.0):
            said = []
            for _ in range(4000):
                r, a = true + sd * rng.normal(size=n), 1 + sd * rng.normal(size=n)
                said.append(verdict(quick(r), quick(a - r)))
            rate = [np.mean([w in x for x in said]) for w in ("misses", "captures", "not settled")]
            lines.append(f"| {b} | {sd:.2f} | {true:.2f} | "
                         + " | ".join(f"{x:.0%}" for x in rate) + " |")  # fmt: skip
    return lines


def quick(x: np.ndarray) -> dict:
    """`spread`'s mean and interval alone; 2.3646 is t at 97.5% on seven degrees of freedom."""
    half = 2.3646 * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": x.mean(), "low": x.mean() - half, "high": x.mean() + half}


def study_scores() -> dict:
    return {(s, run): {key: json.loads((RUNS / run / f"seed={s}/scores_{step}.json").read_text())
                       ["values"] for key, step in AT.items()}
            for s in SEEDS for run in ("combined", "both_off", "L_off", "D1_off")}  # fmt: skip


def main() -> int:
    if "--power" in sys.argv:
        POWER.write_text("\n".join(power_report()) + "\n")
        print(POWER.read_text())
        return 0
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    processes = int(args[1]) if len(args) > 1 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    specs = [{**common, "seed": s, "behavior": b, "unclipped": u}
             for u in (False, True) for b in ("D1", "L") for s in SEEDS]  # fmt: skip
    free, need = shutil.disk_usage(ROOT).free / 2**30, still_needed_gb(specs, processes)
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        pairs = [(s, b, COMBINED) for s in SEEDS for b in ("L", "D1")]
        for (s, b, _), found in zip(pairs, pool.map(br.check, *zip(*pairs, strict=True)),
                                    strict=True):  # fmt: skip
            print(s, b, found, flush=True)
        same = list(pool.map(exact, [{**common, "seed": s} for s in SEEDS]))
        print("unchanged replay bit-exact, by seed:", same, flush=True)
        if not all(same):
            print("STOP: a replay does not reproduce its original, so nothing is run")
            return 1
        if "--check" in sys.argv:
            return 0
        new = {("replay_unclipped" if d["unclipped"] else "replay", d["seed"], d["behavior"]): d
               for d in pool.map(job, specs)}  # fmt: skip
    OUT.write_text("\n".join(report(new, study_scores())) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
