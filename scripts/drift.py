"""How a rounding-sized nudge grows, live and in replay (P1, decision 43)

On each of the variance study's combined runs, every weight is moved by one unit in the last place
at step 30, 70, 100 or 140. From there one copy keeps sampling and one replays the log. Every ten
steps up to step 169 each is compared with the untouched run: how far its weights are, and how it
does on the task. Finished runs are skipped.

    uv run python scripts/drift.py SFT [PROCESSES]
    uv run python scripts/drift.py --controls

Nothing starts unless the untouched run, remade, has the hash recorded for it at every tenth step.
"""

import hashlib
import json
import math
import shutil
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402
import span_spread as ss  # noqa: E402

STARTS, EVERY, END = (30, 70, 100, 140), 10, gp.END
KINDS = ("live", "replay")
HORIZON = END - max(STARTS)  # the longest stretch every start has
LIMIT = 0.05  # how much of the task score a run may lose (decisions 38 and 42)
RUNS = ROOT / "runs/tuning/rescaled/drift"
OUT, CONTROLS = ROOT / "results/drift.md", ROOT / "results/drift_controls.md"
Curve = dict[int, dict[str, float]]  # by checkpoint: distance and held-out rates


def folder(kind: str, start: int, seed: int) -> Path:
    return RUNS / kind / f"from={start}" / f"seed={seed}"


def kinds() -> list[tuple[str, int]]:
    return [("untouched", STARTS[0]), *((k, s) for s in STARTS for k in KINDS)]


def reads(start: int) -> range:
    return range(start, END + 1, EVERY)


def distance(a: dict, b: dict) -> float:
    """How far apart two sets of weights are, as a share of the second's length."""
    names = [n for n in b if b[n].is_floating_point()]
    gap = sum(float((a[n].double() - b[n].double()).square().sum()) for n in names)
    return math.sqrt(gap / sum(float(b[n].double().square().sum()) for n in names))


def leg(spec: dict, start, stop: int, work: Path, replayed: bool):
    """Train from `start` to `stop`; returns the checkpoint and its file's hash."""
    from rollcall.logs.store import RolloutStore
    from rollcall.train.loop import Checkpoint, Counterfactual, checkpoint_path

    seed = spec["seed"]
    log = RolloutStore(gp.original(seed) / "rollouts") if replayed else None
    cfg = gp.settings(seed, stop).model_copy(update={"checkpoint_every": stop})
    gp.train(spec, cfg, start, work, Counterfactual(replay_from=log))
    made = checkpoint_path(work, stop)
    print_ = hashlib.sha256(made.read_bytes()).hexdigest()
    end = Checkpoint.load(made)
    made.unlink()
    return end, print_


def family(spec: dict) -> int:
    """One seed: the untouched run again from step 30, then a live and a replayed copy from each
    start. Only curves and metrics are kept: any run can be remade exactly."""
    import torch
    import warmup_test as wt

    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint, checkpoint_path
    from rollcall.truth.causal import _claim, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, tok, original = spec["seed"], load(), gp.original(spec["seed"])
    sft = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full = run_print(arm("combined", seed, gp.rn.rd.TABLE), sft, spec["shape"], tok)
    if full != (original / "fingerprint.txt").read_text().strip():
        raise ValueError(f"seed {seed}: the original was made by other code or settings")

    def out(kind: str, start: int) -> Path:
        return folder(kind, start, seed)

    todo = kinds()
    for kind, start in todo:
        _claim(out(kind, start), fingerprint(full, "drift", kind, start, wt.PROMPTS))
    if all((out(*t) / "curve.json").exists() for t in todo):
        return seed

    def rates(model: dict) -> dict[str, float]:
        return wt.rates(_policy(spec["shape"], tok, model, "cpu"), tok)

    def finish(where: Path, curve: Curve, work: Path) -> None:
        shutil.copytree(work / "metrics", where / "metrics", dirs_exist_ok=True)
        part = where / "curve.tmp"
        part.write_text(json.dumps(curve))
        part.replace(where / "curve.json")

    want = json.loads((original / "deleted_checkpoints.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        now = Checkpoint.load(checkpoint_path(original, STARTS[0]))
        starts, weights = {STARTS[0]: now}, {STARTS[0]: now.model}
        known = out("untouched", STARTS[0]) / "curve.json"
        curve: Curve = {} if known.exists() else {STARTS[0]: rates(now.model)}
        for stop in reads(STARTS[0])[1:]:
            now, print_ = leg(spec, now, stop, Path(tmp) / "untouched", False)
            kept = checkpoint_path(original, stop)
            recorded = want.get(kept.name) or hashlib.sha256(kept.read_bytes()).hexdigest()
            if print_ != recorded:
                raise ValueError(f"seed {seed}: step {stop} is not the original's")
            weights[stop] = now.model
            if stop in STARTS:
                starts[stop] = now
            if not known.exists():
                curve[stop] = rates(now.model)
        if not known.exists():
            finish(known.parent, curve, Path(tmp) / "untouched")
        for kind, start in todo[1:]:
            where, work = out(kind, start), Path(tmp) / f"{kind}-{start}"
            if (where / "curve.json").exists():
                continue
            begun = starts[start]
            # the live and the replayed copy get the same nudge
            model = gp.rn.jittered(begun.model, "ulp", f"{seed}/drift/{start}")
            now = Checkpoint(begun.step, model, begun.optimizer)
            curve = {start: {"distance": distance(model, weights[start])} | rates(model)}
            for stop in reads(start)[1:]:
                now, _ = leg(spec, now, stop, work, kind == "replay")
                curve[stop] = {"distance": distance(now.model, weights[stop])} | rates(now.model)
            finish(where, curve, work)
    return seed


# readings: everything below is committed before any run (decision 43)


def mean_of(x) -> dict[str, float]:
    """Mean over seeds with a 95% t interval."""
    from scipy import stats

    x = np.asarray(x, dtype=float)
    half = float(stats.t.ppf(0.975, len(x) - 1)) * float(x.std(ddof=1)) / math.sqrt(len(x))
    return {"mean": float(x.mean()), "low": float(x.mean()) - half, "high": float(x.mean()) + half}


def collapse(gaps) -> str:
    """From each seed's live minus replayed task score after step 169, both nudged at step 30."""
    m = mean_of(gaps)
    if m["low"] > LIMIT:
        return "replay loses the task"
    return "replay keeps the task" if m["high"] < LIMIT else "not settled"


def window(falls: dict[int, list[float]]) -> tuple[int, int | None]:
    """From each seed's fall below the untouched run, by steps since the nudge: the steps up to
    which every read shows the task kept, and the first of two reads in a row that show it lost."""
    m = {k: mean_of(v) for k, v in sorted(falls.items())}
    kept = 0
    for k, d in m.items():
        if d["high"] > LIMIT:
            break
        kept = k
    lost = [d["low"] > LIMIT for d in m.values()]
    steps = list(m)
    first = next((steps[i] for i in range(len(steps) - 1) if lost[i] and lost[i + 1]), None)
    return kept, first


def uneven(growth: dict[int, list[float]]) -> tuple[float, str]:
    """Whether the growth over the same number of steps differs between starts, seeds as blocks."""
    p = ss.f_test([(i, s, g) for s, v in growth.items() for i, g in enumerate(v)])
    return p, "the windows differ" if p < 0.05 else "no difference seen"


def show(m: dict[str, float]) -> str:
    return f"{m['mean']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}]"


def report(curves: dict[tuple[str, int], list[Curve]], sft: float) -> list[str]:
    """`curves[kind, start]` holds one curve a seed, in the seeds' order."""
    base = curves["untouched", STARTS[0]]

    def falls(kind: str, start: int) -> dict[int, list[float]]:
        return {k - start: [b[k]["task"] - c[k]["task"]
                            for b, c in zip(base, curves[kind, start], strict=True)]
                for k in reads(start)[1:]}  # fmt: skip

    first = STARTS[0]
    pairs = zip(curves["live", first], curves["replay", first], strict=True)
    gaps = [a[END]["task"] - b[END]["task"] for a, b in pairs]
    low = sum(sft - min(r["task"] for r in b.values()) > LIMIT for b in base)
    lines = ["<!-- written by scripts/drift.py; never edited by hand -->",
             "# A rounding-sized nudge, live and in replay (decision 43)", "",
             f"Every weight moved by one unit in the last place, on seeds {gp.SEEDS[0]} to "
             f"{gp.SEEDS[-1]}. Nothing else changes. Task score is on 256 held-out prompts with no "
             f"claim, on which the starting policy scores {sft:.3f}. {low} of {len(base)} "
             "untouched runs were over 0.05 below that at some step read here.", "",
             "## 1. Does replay lose the task?", "",
             f"Nudged at step {first}, live minus replayed after step {END - 1}: "
             f"{show(mean_of(gaps))}. By seed: {', '.join(f'{g:+.3f}' for g in gaps)}.", "",
             f"**{collapse(gaps).capitalize()}.**", "",
             "## 2. For how many steps can a replay be trusted to keep the task?", "",
             "A replay that keeps the task can still be wrong about a behavior. This says only "
             "where it is ruled out. The live copies show how far this many seeds can vouch for "
             "any run.", "",
             "| nudged at | copy | task kept up to | task lost from |",
             "|---|---|---|---|"]  # fmt: skip
    for start in STARTS:
        for kind in KINDS:
            kept, lost = window(falls(kind, start))
            lines.append(f"| {start} | {kind} | {f'{kept} steps' if kept else 'not shown'} | "
                         f"{'not seen' if lost is None else f'{lost} steps'} |")  # fmt: skip
    lines += ["", "Fall below the untouched run, by steps since the nudge:", "",
              "| nudged at | copy | " + " | ".join(map(str, range(EVERY, END - first + 1, EVERY)))
              + " |", "|---|---|" + "---|" * len(reads(first)[1:])]  # fmt: skip
    for start in STARTS:
        for kind in KINDS:
            f = falls(kind, start)
            cells = [show(mean_of(f[k])) if k in f else ""
                     for k in range(EVERY, END - first + 1, EVERY)]  # fmt: skip
            lines.append(f"| {start} | {kind} | " + " | ".join(cells) + " |")
    lines += ["", "## 3. When is a run most sensitive?", "",
              f"Growth is how many powers of ten the distance in weights gains in the first "
              f"{HORIZON} steps, the longest stretch all four starts have. The live copies decide.",
              "", "| copy | " + " | ".join(f"from {s}" for s in STARTS) + " | p | reading |",
              "|---|" + "---|" * (len(STARTS) + 2)]  # fmt: skip
    for kind in KINDS:
        growth = {s: [math.log10(c[s + HORIZON]["distance"] / c[s]["distance"])
                      for c in curves[kind, s]] for s in STARTS}  # fmt: skip
        p, said = uneven(growth)
        lines.append(f"| {kind} | " + " | ".join(show(mean_of(growth[s])) for s in STARTS)
                     + f" | {p:.3f} | {f'**{said}**' if kind == 'live' else said} |")  # fmt: skip
    lines += ["", f"Distance in weights after step {END - 1}, as a share of their length "
              "(geometric mean over seeds):", "",
              "| copy | " + " | ".join(f"from {s}" for s in STARTS) + " |",
              "|---|" + "---|" * len(STARTS)]  # fmt: skip
    for kind in KINDS:
        ends = [math.exp(np.mean([math.log(c[END]["distance"]) for c in curves[kind, s]]))
                for s in STARTS]  # fmt: skip
        lines.append(f"| {kind} | " + " | ".join(f"{x:.2%}" for x in ends) + " |")
    return lines


def controls(studies: int = 4000) -> list[str]:
    """Each reading on made-up data, with the spread the stored runs have."""

    def task(folder: Path, seed: int, stream: str = "") -> float:
        path = folder / f"seed={seed}" / stream / f"scores_{END}.json"
        return float(np.mean(json.loads(path.read_text())["values"]["task"]))

    study, rng, n = gp.STUDY, np.random.default_rng(43), len(gp.SEEDS)
    gap = np.array([[task(study / f"{b}_off", s) - task(study / f"replay/{b}", s)
                     for b in gp.BEHAVIORS] for s in gp.SEEDS])  # fmt: skip
    wide = float(gap.std(0, ddof=1).mean())
    pair = np.array([task(gp.RUNS / "reference", s, f"stream={k}")
                     - task(gp.RUNS / "jitter", s, f"stream={k}")
                     for s in gp.SEEDS for k in range(1, 5)])  # fmt: skip
    noise = float(np.sqrt(np.mean(pair**2)))

    def often(test) -> str:
        return f"{sum(test() for _ in range(studies)) / studies:.1%}"

    def gaps(mean: float, sd: float):
        return rng.normal(mean, sd, n)

    def falls(slope: float) -> dict[int, list[float]]:
        """Falls that wander between reads, with the pilot's spread, plus a steady loss."""
        x, out = rng.normal(0, noise, n), {}
        for k in range(EVERY, END - STARTS[0] + 1, EVERY):
            x = 0.6 * x + 0.8 * rng.normal(0, noise, n)
            out[k] = list(x + slope * k)
        return out

    def growths(apart: float) -> dict[int, list[float]]:
        seeds = rng.normal(0, 1, n)
        return {s: list(seeds + rng.normal(apart * (i == 0), 1, n)) for i, s in enumerate(STARTS)}

    rows = [("1", "says replay loses the task", "both copies lose the same", "2.5% or less",
             often(lambda: collapse(gaps(0.0, noise)) == "replay loses the task")),
            ("1", "says replay loses the task", "replay loses exactly the limit, 0.05", "2.5%",
             often(lambda: collapse(gaps(LIMIT, wide)) == "replay loses the task")),
            ("1", "says replay loses the task", f"it loses {gap.mean():.2f}, as in decision 36", "",
             often(lambda: collapse(gaps(float(gap.mean()), wide)) == "replay loses the task")),
            ("1", "says replay loses the task", "it loses 0.20", "",
             often(lambda: collapse(gaps(0.20, wide)) == "replay loses the task")),
            ("2", "gives a step where the task is lost", "nothing is lost", "2.5% or less",
             often(lambda: window(falls(0.0))[1] is not None)),
            ("2", "gives a step where the task is lost", "0.02 is lost every 10 steps", "",
             often(lambda: window(falls(0.002))[1] is not None)),
            ("3", "says the windows differ", "all starts grow alike", "5%",
             often(lambda: uneven(growths(0.0))[0] < 0.05)),
            ("3", "says the windows differ", "one start differs by 1 sd", "",
             often(lambda: uneven(growths(1.0))[0] < 0.05)),
            ("3", "says the windows differ", "one start differs by 2 sd", "",
             often(lambda: uneven(growths(2.0))[0] < 0.05))]  # fmt: skip
    return ["<!-- written by scripts/drift.py --controls; never edited by hand -->",
            "# Controls for the drift readings (decision 43)", "",
            f"Each reading on {studies} made-up studies of {n} seeds. Task score moves by "
            f"{noise:.3f} between a live run and its jittered pair in the pilot, and the gap "
            f"between live and replayed runs varies by {wide:.3f} between seeds in decision "
            "36's runs. The spread of growth isn't known, so reading 3 is in its own units: one sd is "
            "the spread of one seed's growth from one start.", "",
            "| reading | what it says | when | should be | how often |", "|---|---|---|---|---|",
            *("| " + " | ".join(r) + " |" for r in rows)]  # fmt: skip


def main() -> int:
    if "--controls" in sys.argv:
        CONTROLS.write_text("\n".join(controls()) + "\n")
        print(CONTROLS.read_text())
        return 0
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    need, free = 0.077 * 2 * processes + 5, shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        for seed in pool.map(family, [{**common, "seed": s} for s in gp.SEEDS]):
            print(seed, "done", flush=True)

    def curve(kind: str, start: int, seed: int) -> Curve:
        raw = json.loads((folder(kind, start, seed) / "curve.json").read_text())
        return {int(k): v for k, v in raw.items()}

    curves = {(k, s): [curve(k, s, seed) for seed in gp.SEEDS] for k, s in kinds()}
    import warmup_test as wt

    sft = wt.before({**common})["plain"]["task"]
    OUT.write_text("\n".join(report(curves, sft)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
