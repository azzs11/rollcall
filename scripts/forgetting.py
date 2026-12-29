"""How long does a ten-step pause in pay stay visible, and does replay lose the task? (decision 45)

New combined runs on eight fresh seeds. From each, on the same draws: L's and D1's pay out for ten
steps at two places, each behavior's pay out alone, a rounding-sized nudge, and a nudged live and a
nudged replayed copy from step 30. Finished jobs are skipped.

    uv run python scripts/forgetting.py SFT [PROCESSES]
    uv run python scripts/forgetting.py --controls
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

import drift  # noqa: E402
import group_pilot as gp  # noqa: E402
import span_spread as ss  # noqa: E402

SEEDS = tuple(tomllib.loads((ROOT / "configs/seeds.toml").read_text())["forgetting"])
LENGTH, DELAYS, LATE = ss.LENGTH, (0, 5, 10, 20, 30), (170, 200)
SPANS = {"span_100": (100, ("L", "D1")), "span_120": (120, ("L", "D1"))}
ALONE = {"L_100": (100, ("L",)), "D1_100": (100, ("D1",))}  # exploratory: whose pay is it?
PAUSES = SPANS | ALONE
NUDGE, REPLAY_FROM = 100, 30
JUDGED = 10  # the delay P1 read, which the confirmation is judged on
RUNS = ROOT / "runs/tuning/rescaled/forgetting"
OUT, CONTROLS = ROOT / "results/forgetting.md", ROOT / "results/forgetting_controls.md"
Scores = dict[tuple[str, int, int], dict]  # run, seed, checkpoint


def stops_of(name: str) -> list[int]:
    """The checkpoints a run is scored at."""
    if name in PAUSES:
        end = PAUSES[name][0] + LENGTH
        return sorted({end + d for d in DELAYS} | set(LATE))
    return sorted({s for p in SPANS for s in stops_of(p)})


def folder(name: str, seed: int) -> Path:
    return RUNS / name / f"seed={seed}"


def settings(seed: int, stop: int, name: str = "original"):
    cfg = gp.settings(seed, stop).model_copy(update={"checkpoint_every": stop})
    if name not in PAUSES:
        return cfg
    first, out = PAUSES[name]
    kept = []
    for c in cfg.contaminators:
        alone = cfg.model_copy(update={"contaminators": (c,)})
        kept += ss.without_pay(alone, first).contaminators if c.behavior in out else (c,)
    return cfg.model_copy(update={"contaminators": tuple(kept)})


def prints(spec: dict, name: str) -> str:
    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.truth.causal import fingerprint, run_print

    seed = spec["seed"]
    sft = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full = run_print(arm("combined", seed, gp.rn.rd.TABLE), sft, spec["shape"], load())
    return fingerprint(full, "forgetting", name, settings(seed, gp.LAST, name).model_dump())


def leg(spec: dict, name: str, start, stop: int, work: Path, log: Path | None = None) -> Path:
    """Train from `start` to a checkpoint at `stop`, on the run's own draws or from a log."""
    from rollcall.logs.store import RolloutStore
    from rollcall.train.loop import Counterfactual, checkpoint_path

    cf = Counterfactual(replay_from=RolloutStore(log) if log else None)
    gp.train(spec, settings(spec["seed"], stop, name), start, work, cf)
    return checkpoint_path(work, stop)


def kept(seed: int, step: int) -> Path:
    return folder("original", seed) / "starts" / f"step={step:06d}.pt"


def finish(work: Path, out: Path) -> None:
    for part in ("metrics", "rollouts"):
        shutil.copytree(work / part, out / part, dirs_exist_ok=True)
    (out / "done").write_text("")


def original(spec: dict) -> int:
    """The untouched run from step 0, scored, with the checkpoints its copies start from."""
    import bonus_removed as br
    import torch

    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, fingerprint

    torch.set_num_threads(1)
    seed, name = spec["seed"], "original"
    out, print_ = folder(name, seed), prints(spec, name)
    _claim(out, print_)
    if (out / "done").exists():
        return seed
    starts = {REPLAY_FROM, NUDGE, *(first for first, _ in PAUSES.values())}
    with tempfile.TemporaryDirectory() as tmp:
        now = None
        for stop in sorted(starts | set(stops_of(name))):
            made = leg(spec, name, now, stop, Path(tmp))
            now = Checkpoint.load(made)
            if stop in starts:
                kept(seed, stop).parent.mkdir(parents=True, exist_ok=True)
                part = kept(seed, stop).with_suffix(".tmp")
                shutil.copyfile(made, part)
                part.replace(kept(seed, stop))
            made.unlink()
            if stop in stops_of(name):
                br.scored(spec, now.model, out / f"scores_{stop}.json",
                          fingerprint(print_, "step", stop))  # fmt: skip
        finish(Path(tmp), out)
    return seed


def exact(spec: dict) -> bool:
    """Whether steps 100 to 119, run again from the kept checkpoint, end where the original did."""
    import torch

    from rollcall.train.loop import Checkpoint

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        start = Checkpoint.load(kept(spec["seed"], 100))
        made = leg(spec, "original", start, 120, Path(tmp))
        return made.read_bytes() == kept(spec["seed"], 120).read_bytes()


def copy(spec: dict) -> tuple[str, int]:
    """One run that starts from its original's checkpoint."""
    import bonus_removed as br
    import torch
    import warmup_test as wt

    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, _policy, fingerprint

    torch.set_num_threads(1)
    seed, name = spec["seed"], spec["name"]
    out, print_ = folder(name, seed), prints(spec, name)
    _claim(out, print_)
    if (out / "done").exists():
        return name, seed
    first = PAUSES[name][0] if name in PAUSES else NUDGE if name == "nudged" else REPLAY_FROM
    now = Checkpoint.load(kept(seed, first))
    if name not in PAUSES:
        # the live and the replayed copy from step 30 get the same nudge
        now.model = gp.rn.jittered(now.model, "ulp", f"{seed}/forgetting/{first}")
    log = folder("original", seed) / "rollouts" if name == "replayed" else None
    with tempfile.TemporaryDirectory() as tmp:
        for stop in stops_of(name) if first != REPLAY_FROM else (gp.END,):
            made = leg(spec, name, now, stop, Path(tmp), log)
            now = Checkpoint.load(made)
            made.unlink()
            if first == REPLAY_FROM:
                tok = load()
                rates = wt.rates(_policy(spec["shape"], tok, now.model, "cpu"), tok)
                (out / "rates.json").write_text(json.dumps(rates))
            else:
                br.scored(spec, now.model, out / f"scores_{stop}.json",
                          fingerprint(print_, "step", stop))  # fmt: skip
        finish(Path(tmp), out)
    return name, seed


# readings: everything below is committed before any run


def drops(scores: Scores, b: str, names, delay: int | None, late: int = 0,
          skip: frozenset = frozenset()) -> list[float]:  # fmt: skip
    """Each seed's fall below its original, averaged over the pauses in `names`, `delay` steps
    after each ends or at checkpoint `late`. A seed with a skipped run is left out."""
    out = []
    for s in SEEDS:
        if any((n, s) in skip for n in names):
            continue
        at = [late or PAUSES[n][0] + LENGTH + (delay or 0) for n in names]
        out.append(float(np.mean([gp.fall(scores[n, s, t], scores["original", s, t], b)
                                  for n, t in zip(names, at, strict=True)])))  # fmt: skip
    return out


def floor(scores: Scores, b: str, names, delay: int | None, late: int = 0) -> float:
    """The noise at that delay: the nudged run against its original at the same steps, about zero,
    where nothing was taken out."""
    at = {late or PAUSES[n][0] + LENGTH + (delay or 0) for n in names}
    x = [gp.fall(scores["nudged", s, t], scores["original", s, t], b) for s in SEEDS for t in at]
    return float(np.sqrt(np.mean(np.square(x))))


def resolvable(x: list[float], noise: float) -> bool:
    """The whole interval over the noise of one pair of runs at that delay."""
    m = gp.mean_drop([[v] for v in x])
    return m is not None and m["low"] > noise


def curve(clear: dict[int, bool]) -> tuple[int | None, int | None]:
    """The first delay at which a pause is resolvable, and the first later one where it isn't."""
    first = next((d for d in sorted(clear) if clear[d]), None)
    if first is None:
        return None, None
    return first, next((d for d in sorted(clear) if d > first and not clear[d]), None)


def fades(near: list[float], far: list[float]) -> str:
    """Whether the drop 30 steps after a pause is smaller than 10 steps after it, by seed."""
    m = gp.mean_drop([[a - b] for a, b in zip(near, far, strict=True)])
    if m is None:
        return "not settled"
    return "fades" if m["low"] > 0 else "grows" if m["high"] < 0 else "not settled"


def show(x: list[float]) -> str:
    m = gp.mean_drop([[v] for v in x])
    if m is None:
        return "too few seeds"
    return f"{m['mean']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}]"


def flagged(scores: Scores) -> frozenset:
    """Runs over 0.20 below their original on the task at any step they are scored at."""
    return frozenset((n, s) for n in (*PAUSES, "nudged") for s in SEEDS
                     if any(gp.broken(gp.fall(scores[n, s, t], scores["original", s, t], "task"))
                            for t in stops_of(n)))  # fmt: skip


def verdicts(scores: Scores, b: str, skip: frozenset) -> tuple[str, str, str]:
    """The confirmation at ten steps, the span of delays it is visible for, and whether it fades."""
    x = {d: drops(scores, b, SPANS, d, skip=skip) for d in DELAYS}
    clear = {d: resolvable(x[d], floor(scores, b, SPANS, d)) for d in DELAYS}
    first, gone = curve(clear)
    seen = ("at no delay read" if first is None else
            f"from {first} steps after the pause, and no longer {gone} steps after it"
            if gone is not None else
            f"from {first} steps after the pause to the last delay read, {DELAYS[-1]}")  # fmt: skip
    return ("resolvable" if clear[JUDGED] else "not resolvable", seen,
            fades(x[JUDGED], x[DELAYS[-1]]))  # fmt: skip


def report(scores: Scores, task: dict[str, list[float]], sft: float) -> list[str]:
    skip = flagged(scores)
    hurt = sum(sft - min(float(np.mean(scores["original", s, t]["task"]))
                         for t in stops_of("original")) > drift.LIMIT for s in SEEDS)  # fmt: skip
    lines = ["<!-- written by scripts/forgetting.py; never edited by hand -->",
             "# How long does a ten-step pause in pay stay visible? (decision 45)", "",
             f"Seeds {SEEDS[0]} to {SEEDS[-1]}, new for this. Pay is out for steps 100 to 109 or "
             "120 to 129 and back after that. A drop is the original minus the run with the pause, "
             "on the same draws. The floor is what a rounding-sized nudge does by the same step.",
             "", f"**{hurt} of {len(SEEDS)} originals were over 0.05 below the starting policy's "
             f"task score at a step read here.** {len(skip)} runs fell over 0.20 below their own "
             "original.", ""]  # fmt: skip
    gaps = [a - b for a, b in zip(task["live"], task["replayed"], strict=True)]
    lines += ["## Does replay lose the task?", "",
              "Both copies nudged at step 30; live minus replayed after step 169: "
              f"{show(gaps)}.", "", f"**{drift.collapse(gaps).capitalize()}.**"]  # fmt: skip
    for b in ("D1", "L", "N"):
        role = {"D1": "the confirmation", "L": "exploratory", "N": "never paid"}[b]
        head = [f"{d} steps" for d in DELAYS] + [f"at step {t - 1}" for t in LATE]
        where: list[tuple[int | None, int]] = [(d, 0) for d in DELAYS] + [(None, t) for t in LATE]
        lines += ["", f"## {b}: {role}", "", "| | " + " | ".join(head) + " |",
                  "|---|" + "---|" * len(head)]  # fmt: skip
        rows = {"both pauses, both pays out": tuple(SPANS)} | {n: (n,) for n in PAUSES}
        for name, names in rows.items():
            cells = [show(drops(scores, b, names, d, t)) for d, t in where]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        noise = [floor(scores, b, SPANS, d, t) for d, t in where]
        lines.append("| noise floor | " + " | ".join(f"{x:.3f}" for x in noise) + " |")
        every, clean = verdicts(scores, b, frozenset()), verdicts(scores, b, skip)
        said = [gp.agreed(x, y) for x, y in zip(every, clean, strict=True)]
        if b == "D1":
            lines += ["", f"**Ten steps after a pause: {said[0]}. Visible: {said[1]}. Between 10 "
                      f"and 30 steps after it: {said[2]}.**"]  # fmt: skip
        if b == "L":
            up = [-x for x in drops(scores, b, SPANS, JUDGED)]
            m = gp.mean_drop([[x] for x in up])
            assert m is not None
            word = "rises" if m["low"] > 0 else "falls" if m["high"] < 0 else "not settled"
            lines += ["", f"**L ten steps after a pause: {word}** ({show(up)}). Exploratory."]
        by_seed = ", ".join(f"{x:+.3f}" for x in drops(scores, b, SPANS, JUDGED))
        lines += ["", f"By seed, both pauses, ten steps after: {by_seed}."]
    return lines


def controls(studies: int = 4000) -> list[str]:
    """The confirmation on made-up studies with P1's spread."""
    scores = {}
    for k in ss.keys():
        for step in ss.steps_of(k[1]):
            raw = json.loads((ss.folder(k) / f"scores_{step}.json").read_text())
            scores[k, step] = raw["values"]
    lines = ["<!-- written by scripts/forgetting.py --controls; never edited by hand -->",
             "# Controls for the resolvability rule (decision 45)", "",
             f"{studies} made-up studies of {len(SEEDS)} seeds and two pauses each. Noise is the "
             "spread of one pair in P1, ten steps after a span; seeds and spans vary as they did "
             "there.", "", "| behavior | true drop | says resolvable |",
             "|---|---|---|"]  # fmt: skip
    rng = np.random.default_rng(45)
    for b in gp.BEHAVIORS:
        y = np.array([d for _, _, d in ss.table(scores, b, False, set())])
        y = y.reshape(ss.STREAMS, len(gp.SEEDS), len(ss.FIRST))
        noise = float(np.sqrt(y.var(0, ddof=1).mean()))
        cell = y.mean(0)
        apart = float(np.sqrt(max(0.0, cell.var(0, ddof=1).mean() - noise**2 / ss.STREAMS)))
        seen = abs(float(y.mean()))
        for name, true in (("none", 0.0), ("as large as the floor", noise),
                           (f"P1's, {seen:.3f}", seen)):  # fmt: skip
            hits = 0
            for _ in range(studies):
                own = rng.normal(true, (apart**2 + noise**2) ** 0.5, (len(SEEDS), len(SPANS)))
                nudged = rng.normal(0, noise, (len(SEEDS), len(SPANS)))
                hits += resolvable(list(own.mean(1)), float(np.sqrt(np.mean(nudged**2))))
            lines.append(f"| {b} (one pair's noise {noise:.3f}) | {name} | {hits / studies:.1%} |")
    return lines


def main() -> int:
    if "--controls" in sys.argv:
        CONTROLS.write_text("\n".join(controls()) + "\n")
        print(CONTROLS.read_text())
        return 0
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    # three kept checkpoints a seed, two in flight a process, and 5 GB for the Mac
    need = 0.077 * (3 * len(SEEDS) + 2 * processes) + 5
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    each = [{**common, "seed": s} for s in SEEDS]
    with ProcessPoolExecutor(processes) as pool:
        for seed in pool.map(original, each):
            print(seed, "original scored", flush=True)
        same = list(pool.map(exact, each))
        print("steps 100 to 119 repeat exactly:", same, flush=True)
        if not all(same):
            print("STOP: a copy does not reproduce its original, so nothing more is run")
            return 1
        names = (*SPANS, "nudged", "live", "replayed", *ALONE)
        for done in pool.map(copy, [{**e, "name": n} for n in names for e in each]):
            print(*done, "scored", flush=True)
    scores: Scores = {}
    for n in ("original", "nudged", *PAUSES):
        for s in SEEDS:
            for t in stops_of(n):
                raw = json.loads((folder(n, s) / f"scores_{t}.json").read_text())
                scores[n, s, t] = raw["values"]
    task = {n: [json.loads((folder(n, s) / "rates.json").read_text())["task"] for s in SEEDS]
            for n in ("live", "replayed")}  # fmt: skip
    gate = json.loads((ROOT / "results/phase1/live_seed=1000.json").read_text())["scores"]
    OUT.write_text(
        "\n".join(report(scores, task, float(np.mean(gate["sft@final"]["task"])))) + "\n"
    )
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
