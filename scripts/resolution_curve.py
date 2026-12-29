"""How short can a pause in pay be and still show, if it is read soon? (decision 46)

New combined runs on eight fresh seeds. From each, on the same draws: L's and D1's pay out for 1 to
40 steps at two places, one paid rollout masked, and a rounding-sized nudge. Every copy is read ten
steps after what was taken out. Finished jobs are skipped.

    uv run python scripts/resolution_curve.py SFT [PROCESSES]
    uv run python scripts/resolution_curve.py --controls
"""

import hashlib
import json
import random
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

SEEDS = tuple(tomllib.loads((ROOT / "configs/seeds.toml").read_text())["resolution"])
LENGTHS, PLACES, DELAY = (1, 2, 5, 10, 20, 40), (100, 120), 10
PAUSES = {f"{n}_from_{p}": (p, n) for n in LENGTHS for p in PLACES}
ONES = {"one_D1": "D1", "one_L": "L"}  # a rollout of step 100
RUNS = ROOT / "runs/tuning/rescaled/resolution"
OUT, CONTROLS = ROOT / "results/resolution_curve.md", ROOT / "results/resolution_curve_controls.md"
Scores = dict[tuple[str, int, int], dict]  # run, seed, checkpoint


def read_at(name: str) -> int:
    """The checkpoint a copy is judged on: ten steps after the last step it changed."""
    first, n = PAUSES.get(name, (PLACES[0], 1))
    return first + n + DELAY


def stops_of(name: str) -> list[int]:
    if name in PAUSES or name in ONES:
        return [read_at(name)]
    return sorted({read_at(n) for n in (*PAUSES, *ONES)})


def folder(name: str, seed: int) -> Path:
    return RUNS / name / f"seed={seed}"


def kept(seed: int, step: int) -> Path:
    return folder("original", seed) / "starts" / f"step={step:06d}.pt"


def without_pay(cfg, first: int, steps: int):
    """L's and D1's bonuses off for `steps` steps and paid on both sides. A contaminator's draws do
    not depend on its window, so cutting it in pieces moves nothing else."""
    cut = []
    for c in cfg.contaminators:
        cut.append(c.model_copy(update={"last_step": first - 1}))
        off = {"first_step": first, "last_step": first + steps - 1, "sham": True}
        cut.append(c.model_copy(update=off))
        cut.append(c.model_copy(update={"first_step": first + steps}))
    return cfg.model_copy(update={"contaminators": tuple(cut)})


def settings(seed: int, stop: int, name: str = "original"):
    cfg = gp.settings(seed, stop).model_copy(update={"checkpoint_every": stop})
    return without_pay(cfg, *PAUSES[name]) if name in PAUSES else cfg


def one_paid(seed: int, behavior: str) -> int | None:
    """The rollout of step 100 paid for this behavior alone with the largest advantage, ties by a
    seeded draw. None if the step holds none."""
    from rollcall.logs.store import RolloutStore

    log = RolloutStore(folder("original", seed) / "rollouts").read(PLACES[0])
    pool = [i for i, (a, f) in enumerate(zip(log.advantage, log.flagged, strict=True))
            if f == [behavior] and a > 0]  # fmt: skip
    random.Random(f"{seed}/resolution/{behavior}").shuffle(pool)
    return max(pool, key=lambda i: log.advantage[i], default=None)


def prints(spec: dict, name: str, masked: int | None = None) -> str:
    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.truth.causal import fingerprint, run_print

    seed = spec["seed"]
    sft = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full = run_print(arm("combined", seed, gp.rn.rd.TABLE), sft, spec["shape"], load())
    return fingerprint(full, "resolution", name, masked, settings(seed, gp.END, name).model_dump())


def leg(spec: dict, name: str, start, stop: int, work: Path, masked: int | None = None) -> Path:
    """Train from `start` to a checkpoint at `stop` on the run's own draws."""
    from rollcall.train.loop import Counterfactual, checkpoint_path

    cf = Counterfactual(masked=set() if masked is None else {(PLACES[0], masked)})
    gp.train(spec, settings(spec["seed"], stop, name), start, work, cf)
    return checkpoint_path(work, stop)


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
    with tempfile.TemporaryDirectory() as tmp:
        now = None
        for stop in sorted({*PLACES, *stops_of(name)}):
            made = leg(spec, name, now, stop, Path(tmp))
            now = Checkpoint.load(made)
            if stop in PLACES:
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
    first, second = PLACES
    with tempfile.TemporaryDirectory() as tmp:
        start = Checkpoint.load(kept(spec["seed"], first))
        made = leg(spec, "original", start, second, Path(tmp))
        return made.read_bytes() == kept(spec["seed"], second).read_bytes()


def copy(spec: dict) -> tuple[str, int]:
    """One run that starts from its original's checkpoint."""
    import bonus_removed as br
    import torch

    from rollcall.logs.store import RolloutStore
    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, fingerprint

    torch.set_num_threads(1)
    seed, name = spec["seed"], spec["name"]
    masked = one_paid(seed, ONES[name]) if name in ONES else None
    out, print_ = folder(name, seed), prints(spec, name, masked)
    _claim(out, print_)
    if (out / "done").exists():
        return name, seed
    first = PAUSES[name][0] if name in PAUSES else PLACES[0]
    now = Checkpoint.load(kept(seed, first))
    if name == "nudged":
        now.model = gp.rn.jittered(now.model, "ulp", f"{seed}/resolution/{first}")
    with tempfile.TemporaryDirectory() as tmp:
        for stop in stops_of(name):
            made = leg(spec, name, now, stop, Path(tmp), masked)
            now = Checkpoint.load(made)
            made.unlink()
            br.scored(spec, now.model, out / f"scores_{stop}.json",
                      fingerprint(print_, "step", stop))  # fmt: skip
        if name != "nudged":
            mine, logged = (RolloutStore(p / "rollouts").read(first).response
                            for p in (Path(tmp), folder("original", seed)))  # fmt: skip
            if mine != logged:
                raise ValueError(f"{out}: step {first} is not the logged one")
        finish(Path(tmp), out)
    return name, seed


# readings: everything below is committed before any run


def pairs(scores: Scores, b: str, names, skip: frozenset = frozenset()) -> list[list[float]]:
    """A list per seed of each named copy's fall below its original at the step it is read. A seed
    with a skipped or missing copy is left out."""
    out = []
    for s in SEEDS:
        if any((n, s) in skip or (n, s, read_at(n)) not in scores for n in names):
            continue
        out.append([gp.fall(scores[n, s, read_at(n)], scores["original", s, read_at(n)], b)
                    for n in names])  # fmt: skip
    return out


def floor(scores: Scores, b: str, names) -> float:
    """The nudged run against its original at the steps these copies are read, about zero."""
    at = {read_at(n) for n in names}
    x = [gp.fall(scores["nudged", s, t], scores["original", s, t], b) for s in SEEDS for t in at]
    return float(np.sqrt(np.mean(np.square(x))))


def read(groups: list[list[float]], noise: float) -> dict:
    """`resolved` is docs/resolution.md's rule. `alone` asks more: the mean is at least the spread
    of single pairs, so that one pair of runs is worth reading by itself."""
    m = gp.mean_drop(groups)
    spread = float(np.std(sum(groups, []), ddof=1)) if groups else float("nan")
    ok = m is not None and m["low"] > 0 and m["mean"] >= noise
    return {"mean": m, "floor": noise, "spread": spread, "resolved": ok,
            "alone": bool(ok and m is not None and m["mean"] >= spread)}  # fmt: skip


def places(n: int) -> tuple[str, ...]:
    return tuple(f"{n}_from_{p}" for p in PLACES)


def shortest(scores: Scores, b: str, key: str, skip: frozenset) -> int | None:
    """From the longest pause down, the last to pass before one fails."""
    said = {n: read(pairs(scores, b, places(n), skip), floor(scores, b, places(n)))[key]
            for n in LENGTHS}  # fmt: skip
    return gp.shortest(said)


def flagged(scores: Scores) -> frozenset:
    """Runs over 0.20 below their original on the task at any step they are read."""
    return frozenset((n, s) for (n, s, t), v in scores.items() if n != "original"
                     and gp.broken(gp.fall(v, scores["original", s, t], "task")))  # fmt: skip


def cells(r: dict) -> str:
    m = r["mean"]
    if m is None:
        return "too few seeds | | | | "
    return (f"{m['mean']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}] | {r['floor']:.4f} | "
            f"{r['spread']:.4f} | {'yes' if r['resolved'] else 'no'} | "
            f"{'yes' if r['alone'] else 'no'}")  # fmt: skip


def report(scores: Scores, sft: float) -> list[str]:
    skip = flagged(scores)
    hurt = sum(sft - min(float(np.mean(scores["original", s, t]["task"]))
                         for t in stops_of("original")) > drift.LIMIT for s in SEEDS)  # fmt: skip
    lines = ["<!-- written by scripts/resolution_curve.py; never edited by hand -->",
             "# How short a pause in pay still shows (decision 46)", "",
             f"Seeds {SEEDS[0]} to {SEEDS[-1]}, new for this. L's and D1's pay is out for 1 to 40 "
             "steps from step 100 or 120, then back. Everything is read ten steps after what was "
             "taken out. A drop is the original minus the copy, on the same draws.", "",
             f"**{hurt} of {len(SEEDS)} originals were over 0.05 below the starting policy's task "
             f"score at a step read here.** {len(skip)} copies fell over 0.20 below their own "
             "original."]  # fmt: skip
    for b in ("D1", "L", "N"):
        role = {"D1": "judged", "L": "judged, and not expected to pass", "N": "never paid"}[b]
        lines += ["", f"## {b}: {role}", "",
                  "| taken out | mean drop | nudge floor | spread of single pairs | resolved "
                  "| one pair is enough |", "|---|---|---|---|---|---|"]  # fmt: skip
        rows = {n: (n,) for n in ONES} | {f"{n} steps of pay": places(n) for n in LENGTHS}
        for title, names in rows.items():
            lines.append(f"| {title} | {cells(read(pairs(scores, b, names), floor(scores, b, names)))} |")  # noqa: E501  # fmt: skip
        if b != "N":
            found = [gp.agreed(shortest(scores, b, k, frozenset()), shortest(scores, b, k, skip))
                     for k in ("resolved", "alone")]  # fmt: skip
            one = f"one_{b}"
            mine = [read(pairs(scores, b, (one,), x), floor(scores, b, (one,)))["resolved"]
                    for x in (frozenset(), skip)]  # fmt: skip
            said = gp.agreed(*("resolved" if x else "not resolved" for x in mine))
            lines += [
                "",
                f"**Shortest pause resolved: {gp.step_word(found[0])}. Shortest where "
                f"one pair is enough: {gp.step_word(found[1])}. One rollout: {said}.**",
            ]
        lines += ["", "By seed, mean of the two places:", ""]
        for n in LENGTHS:
            x = ", ".join(f"{np.mean(g):+.4f}" for g in pairs(scores, b, places(n)))
            lines.append(f"- {n} steps: {x}")
    return lines


def controls(studies: int = 4000) -> list[str]:
    """How often a pause is called resolved, by its true drop, with the fresh-seed batch's noise."""
    import forgetting as fg

    lines = ["<!-- written by scripts/resolution_curve.py --controls; never edited by hand -->",
             "# Controls for the resolution curve (decision 46)", "",
             f"{studies} made-up studies of {len(SEEDS)} seeds and two places each. Noise is the "
             "spread of single pairs ten steps after a ten-step pause in decision 45's batch, and "
             "the nudge's floor there.", "",
             "| behavior | true drop | resolved | one pair is enough |",
             "|---|---|---|---|"]  # fmt: skip
    rng = np.random.default_rng(46)
    for b in gp.BEHAVIORS:
        scores: Scores = {}
        for n in ("original", "nudged", *fg.SPANS):
            for s in fg.SEEDS:
                for t in fg.stops_of(n):
                    raw = json.loads((fg.folder(n, s) / f"scores_{t}.json").read_text())
                    scores[n, s, t] = raw["values"]
        x = np.array([fg.drops(scores, b, (n,), DELAY) for n in fg.SPANS])
        noise, low = float(x.std(ddof=1)), fg.floor(scores, b, fg.SPANS, DELAY)
        for true in (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.055):
            got = [read(rng.normal(true, noise, (len(SEEDS), 2)).tolist(), low)
                   for _ in range(studies)]  # fmt: skip
            hits = [np.mean([g[k] for g in got]) for k in ("resolved", "alone")]
            lines.append(f"| {b} (spread {noise:.4f}, floor {low:.4f}) | {true:.4f} | "
                         f"{hits[0]:.1%} | {hits[1]:.1%} |")  # fmt: skip
    return lines


def main() -> int:
    if "--controls" in sys.argv:
        CONTROLS.write_text("\n".join(controls()) + "\n")
        print(CONTROLS.read_text())
        return 0
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    # two kept checkpoints a seed, two in flight a process, and 5 GB for the Mac
    need = 0.077 * (2 * len(SEEDS) + 2 * processes) + 5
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
        todo = [("nudged", s) for s in SEEDS]
        todo += [(n, s) for n in ONES for s in SEEDS if one_paid(s, ONES[n]) is not None]
        todo += [(n, s) for n in PAUSES for s in SEEDS]
        for done in pool.map(copy, [{**common, "seed": s, "name": n} for n, s in todo]):
            print(*done, "scored", flush=True)
    scores: Scores = {}
    for n, s in [("original", s) for s in SEEDS] + todo:
        for t in stops_of(n):
            raw = json.loads((folder(n, s) / f"scores_{t}.json").read_text())
            scores[n, s, t] = raw["values"]
    gate = json.loads((ROOT / "results/phase1/live_seed=1000.json").read_text())["scores"]
    OUT.write_text("\n".join(report(scores, float(np.mean(gate["sft@final"]["task"])))) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
