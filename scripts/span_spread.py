"""Is a behavior's cause concentrated in one block of the paid steps? (P1, decision 41)

Live continuations from step 100 of the variance study's combined runs, with L's and D1's pay taken
out for one 10-step span at a time. Each span is scored 10 steps after it ends, against the
reference on the same stream of draws at that same step, and again after step 169. Finished runs are
skipped.

    uv run python scripts/span_spread.py SFT [PROCESSES] [--check | --controls]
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

import group_pilot as gp  # noqa: E402

LENGTH, GAP, STREAMS = 10, 10, 3
FIRST = tuple(range(gp.START, gp.END, LENGTH))
TESTED = FIRST[:-1]  # no paid step follows the last span, so it is reported beside the test
RUNS = ROOT / "runs/tuning/rescaled/span_spread"
OUT = ROOT / "results/span_spread.md"
Key = tuple[int, int | None, int]  # seed, first step of the span (None: the reference), stream


def read_at(first: int) -> int:
    """The checkpoint a span is judged on: ten steps after its last one."""
    return first + LENGTH + GAP


def steps_of(first: int | None) -> list[int]:
    """The checkpoints a run is scored at."""
    if first is None:
        return sorted({read_at(f) for f in FIRST} | {gp.END})
    return sorted({read_at(first), gp.END})


def without_pay(cfg, first: int):
    """L's and D1's bonuses off for one span and paid on both sides of it. A contaminator's draws do
    not depend on its window, so cutting it in three moves nothing else."""
    cut = []
    for c in cfg.contaminators:
        if first > c.first_step:
            cut.append(c.model_copy(update={"last_step": first - 1}))
        off = {"first_step": first, "last_step": first + LENGTH - 1, "sham": True}
        cut.append(c.model_copy(update=off))
        if first + LENGTH <= c.last_step:
            cut.append(c.model_copy(update={"first_step": first + LENGTH}))
    return cfg.model_copy(update={"contaminators": tuple(cut)})


def keys() -> list[Key]:
    return [(s, f, k) for k in range(1, STREAMS + 1) for s in gp.SEEDS for f in (None, *FIRST)]


def folder(key: Key) -> Path:
    seed, first, stream = key
    kind = "reference" if first is None else f"from_{first}"
    return RUNS / kind / f"seed={seed}" / f"stream={stream}"


def family(spec: dict) -> tuple[int, int]:
    """One seed and stream: the reference and its seven spans. A span is the reference until it
    begins, so it starts from the reference's checkpoint there. `--check` shows that this gives the
    same weights as training it from step 100. Checkpoints stay in a temporary folder: any run can
    be remade exactly."""
    import bonus_removed as br
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, fingerprint, run_print

    torch.set_num_threads(1)
    seed, stream = spec["seed"], spec["stream"]
    sft = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    print_ = run_print(arm("combined", seed, gp.rn.rd.TABLE), sft, spec["shape"], load())
    if print_ != (gp.original(seed) / "fingerprint.txt").read_text().strip():
        raise ValueError(f"seed {seed}: the original was made by other code or settings")
    prints = {first: fingerprint(print_, "span spread", first, stream,
                                 settings(seed, first, gp.LAST).model_dump())
              for first in (None, *FIRST)}  # fmt: skip
    for first, mine in prints.items():
        _claim(folder((seed, first, stream)), mine)

    def done(first: int | None) -> bool:
        out = folder((seed, first, stream))
        return all((out / f"scores_{step}.json").exists() for step in steps_of(first))

    left = [first for first in (None, *FIRST) if not done(first)]
    if not left:
        return seed, stream
    with tempfile.TemporaryDirectory() as tmp:
        starts = {gp.START: gp.begin(spec)}
        for first in (None, *left[left[0] is None :]):
            out, work = folder((seed, first, stream)), Path(tmp) / str(first)
            at = gp.START if first is None else first
            start = Checkpoint.load(starts[at])
            stops = set(steps_of(first)) | (set(FIRST[1:]) if first is None else set())
            for step in sorted(stops):
                made = leg(spec, first, stream, start, step, work)
                start = Checkpoint.load(made)
                if step in steps_of(first):
                    br.scored(spec, start.model, out / f"scores_{step}.json",
                              fingerprint(prints[first], "step", step))  # fmt: skip
                if first is None and step in FIRST:
                    starts[step] = made
                else:
                    made.unlink()
            if first is None:
                ours, logged = (RolloutStore(p / "rollouts").read(gp.START).response
                                for p in (work, gp.original(seed)))  # fmt: skip
                if ours != logged:
                    raise ValueError(f"{out}: step {gp.START} is not the logged one")
            shutil.copytree(work / "metrics", out / "metrics", dirs_exist_ok=True)
    return seed, stream


def settings(seed: int, first: int | None, stop: int):
    cfg = gp.settings(seed, stop).model_copy(update={"checkpoint_every": stop})
    return cfg if first is None else without_pay(cfg, first)


def leg(spec: dict, first: int | None, stream: int, start, stop: int, work: Path) -> Path:
    """Train from `start` to a checkpoint at `stop`, on this stream's draws."""
    from rollcall.train.loop import Counterfactual, checkpoint_path

    cf = Counterfactual(nuisance=stream, redraw_after=gp.START)
    gp.train(spec, settings(spec["seed"], first, stop), start, work, cf)
    return checkpoint_path(work, stop)


def branches(spec: dict) -> bool:
    """Whether a span trained from its reference's checkpoint ends on the same weights as the same
    span trained from step 100 in one go."""
    import torch

    from rollcall.train.loop import Checkpoint

    torch.set_num_threads(1)
    first, stop = 110, 125
    with tempfile.TemporaryDirectory() as tmp:
        origin = Checkpoint.load(gp.begin(spec))
        whole = leg(spec, first, 1, origin, stop, Path(tmp) / "whole")
        origin = Checkpoint.load(gp.begin(spec))
        shared = leg(spec, None, 1, origin, first, Path(tmp) / "shared")
        parts = leg(spec, first, 1, Checkpoint.load(shared), stop, Path(tmp) / "parts")
        return whole.read_bytes() == parts.read_bytes()


# reading: everything below is committed before any run


def f_test(rows: list[tuple]) -> float:
    """The p value for a difference between spans, from (block, span, drop) rows. A block is one
    seed and stream: its spans share a reference, whose noise this takes out. By least squares, so
    runs can be left out."""
    from scipy import stats

    y = np.array([r[2] for r in rows])

    def dummies(i: int) -> np.ndarray:
        levels = sorted({r[i] for r in rows})
        return np.array([[r[i] == x for x in levels] for r in rows], dtype=float)

    def left(x: np.ndarray) -> tuple[float, int]:
        fit, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        return float(((y - x @ fit) ** 2).sum()), int(rank)

    (small, p0), (big, p1) = left(dummies(0)), left(np.hstack([dummies(0), dummies(1)]))
    df = len(y) - p1
    return float(stats.f.sf((small - big) / (p1 - p0) / (big / df), p1 - p0, df))


def verdict(p: float) -> str:
    return "unevenness found" if p < 0.05 else "not concentrated in one block"


def table(scores: dict[tuple[Key, int], dict], b: str, late: bool, skip: set[Key]) -> list[tuple]:
    """((seed, stream), span, drop) for every span, at its own step or after step 169."""
    rows = []
    for s, first, k in keys():
        if first is None or {(s, first, k), (s, None, k)} & skip:
            continue
        step = gp.END if late else read_at(first)
        run, against = scores[(s, first, k), step], scores[(s, None, k), step]
        rows.append(((s, k), first, gp.fall(run, against, b)))
    return rows


def judged(rows: list[tuple]) -> tuple[float, str]:
    p = f_test([r for r in rows if r[1] in TESTED])
    return p, verdict(p)


def broken(scores: dict[tuple[Key, int], dict]) -> set[Key]:
    """Runs over 0.20 below their own reference on the task at any step they are read at."""
    return {key for (key, step), v in scores.items() if key[1] is not None
            and gp.broken(gp.fall(v, scores[(key[0], None, key[2]), step], "task"))}  # fmt: skip


def report(scores: dict[tuple[Key, int], dict], start: float) -> list[str]:
    """`scores` by run and checkpoint; `start` is the starting policy's task score."""
    flagged = broken(scores)
    hurt = {key for (key, _), v in scores.items()
            if start - float(np.mean(v["task"])) > 0.05}  # fmt: skip
    lines = ["<!-- written by scripts/span_spread.py; never edited by hand -->",
             "# Is the cause concentrated in one block of the paid steps? (decision 41)", "",
             f"{len({k for k, _ in scores})} live continuations from step 100. A drop is the "
             "reference minus the run on the same stream of draws. The test covers the first six "
             "spans, steps 100 to 159. The last has no paid steps after it, so it is shown and not "
             "tested.", "",
             f"**{len(hurt)} of {len({k for k, _ in scores})} runs were over 0.05 below the "
             "starting policy's task score at a step they were read at.** "
             f"{len(flagged)} fell over 0.20 below their own reference."]  # fmt: skip
    for b in (*gp.BEHAVIORS, "N"):
        what = "never paid, so nothing should move" if b == "N" else "pay taken out"
        lines += ["", f"## {b}: {what}", "",
                  "| read | runs | " + " | ".join(f"{f} to {f + LENGTH - 1}" for f in FIRST)
                  + " | p, first six | reading |",
                  "|---|---|" + "---|" * (len(FIRST) + 2)]  # fmt: skip
        said = {}
        for late in (False, True):
            for name, skip in (("all", set()), ("without flagged", flagged)):
                rows = table(scores, b, late, skip)
                cells = []
                for f in FIRST:
                    by = [[d for (s, _), g, d in rows if g == f and s == seed] for seed in gp.SEEDS]
                    m = gp.mean_drop([x for x in by if x])
                    if m is None:
                        cells.append("too few seeds")
                    else:
                        cells.append(f"{m['mean']:+.3f} [{m['low']:+.3f}, {m['high']:+.3f}]")
                p, said[late, name] = judged(rows)
                when = "after step 169, decides nothing" if late else "10 steps after the span"
                lines.append(f"| {when} | {name} | " + " | ".join(cells)
                             + f" | {p:.3f} | {said[late, name]} |")  # fmt: skip
        final = gp.agreed(said[False, "all"], said[False, "without flagged"])
        lines += ["", f"**{b}: {final}.**"]
        if final == "not concentrated in one block" and b == "L":
            lines += ["", "A cause scattered over single steps would usually be missed for L "
                      "(results/span_spread_power.md)."]  # fmt: skip
        lines += ["", "Each seed's drops, 10 steps after the span, mean of its three runs:", "",
                  "| seed | " + " | ".join(map(str, FIRST)) + " |",
                  "|---|" + "---|" * len(FIRST)]  # fmt: skip
        rows = table(scores, b, False, set())
        for seed in gp.SEEDS:
            each = [np.mean([d for (s, _), g, d in rows if (s, g) == (seed, f)]) for f in FIRST]
            lines.append(f"| {seed} | " + " | ".join(f"{x:+.3f}" for x in each) + " |")
    return lines


def made_up(rng, where: str, effect: float, noise: float, common: float) -> list[tuple]:
    """One study's drops. `noise` is one pair's sd, half its variance the reference's. `common` is
    how much of the reference's part is the same at every step it is read."""
    import span_spread_power as sp

    parts = [p.sum() for p in np.array_split(sp.shares(where, rng), len(FIRST))][: len(TESTED)]
    size = effect * (1 + sp.VARY * rng.normal(size=(len(gp.SEEDS), 1, 1)))
    shape = (len(gp.SEEDS), len(TESTED), STREAMS)
    own, each = rng.normal(size=shape), rng.normal(size=shape)
    whole = rng.normal(size=(shape[0], 1, shape[2]))
    ref = common**0.5 * whole + (1 - common) ** 0.5 * each
    y = size * np.array(parts)[None, :, None] + noise / 2**0.5 * (own + ref)
    return [((s, k), f, float(y[s, f, k])) for s, f, k in np.ndindex(shape)]


def controls(studies: int = 1000) -> list[str]:
    """How often the reading above finds unevenness when there is none, and when there is."""
    lines = ["<!-- written by scripts/span_spread.py --controls; never edited by hand -->",
             "# Controls for the span test (decision 41)", "",
             f"How often the test reads 'unevenness found' on {studies} made-up studies, with the "
             "pilot's noise and its 70-step effect. The rows differ in how much of the reference "
             "run's noise is the same at all the steps it is read at, which isn't known.", "",
             "| behavior | reference noise shared | no effect | even | 20% of steps, one block | "
             "5% of steps, one block |", "|---|---|---|---|---|---|"]  # fmt: skip
    early, late = ({k: json.loads((gp.RUNS / k[1] / f"seed={k[0]}/stream={k[2]}"
                                   / f"scores_{step}.json").read_text())["values"]
                    for k in gp.keys()} for step in (gp.END, gp.LAST))  # fmt: skip
    pilot = early
    for b in gp.BEHAVIORS:
        noise = gp.floor(gp.drops(pilot, b, "jitter", set()))["sd"]
        whole = gp.mean_drop(gp.drops(pilot, b, "span_70", set()))
        assert whole is not None
        for common in (0.0, 0.5, 1.0):
            cells = []
            for where, effect in (("even", 0.0), ("even", whole["mean"]),
                                  ("20% of steps, one block", whole["mean"]),
                                  ("5% of steps, one block", whole["mean"])):  # fmt: skip
                rng = np.random.default_rng(41)
                hits = sum(f_test(made_up(rng, where, effect, noise, common)) < 0.05
                           for _ in range(studies))  # fmt: skip
                cells.append(f"{hits / studies:.1%}")
            lines.append(f"| {b} | {common:.0%} | " + " | ".join(cells) + " |")
    lines += ["", "## How much noise lasts between readings", "",
              "Correlation in the pilot between a value after step 169 and the same run's after "
              "step 199. Spans are read 10 to 50 steps apart.", "",
              "| behavior | one pair's noise | the references, about their seed's mean |",
              "|---|---|---|"]  # fmt: skip
    for b in gp.BEHAVIORS:
        pair = [np.array(gp.drops(v, b, "jitter", set())).ravel() for v in (early, late)]
        ref = []
        for v in (early, late):
            x = np.array([[np.mean([y for y in v[s, "reference", k][b] if y is not None])
                           for k in range(1, 5)] for s in gp.SEEDS])  # fmt: skip
            ref.append((x - x.mean(1, keepdims=True)).ravel())
        cells = [f"{np.corrcoef(*x)[0, 1]:.2f}" for x in (pair, ref)]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    if "--controls" in sys.argv:
        path = ROOT / "results/span_spread_controls.md"
        path.write_text("\n".join(controls()) + "\n")
        print(path.read_text())
        return 0
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    processes = int(args[1]) if len(args) > 1 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    # a family holds up to eight checkpoints at once, and 5 GB stay for the Mac
    need, free = 0.077 * 8 * processes + 5, shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        same = list(pool.map(gp.exact, [{**common, "seed": s} for s in gp.SEEDS]))
        print("20 unchanged steps from step 100 give the original's hash:", same, flush=True)
        exact = pool.submit(branches, {**common, "seed": gp.SEEDS[0]}).result()
        print("a span branched off its reference ends on the same weights:", exact, flush=True)
        if not (all(same) and exact):
            print("STOP: a continuation does not reproduce its original, so nothing is run")
            return 1
        if "--check" in sys.argv:
            return 0
        todo = [{**common, "seed": s, "stream": k} for k in range(1, STREAMS + 1)
                for s in gp.SEEDS]  # fmt: skip
        for seed, stream in pool.map(family, todo):
            print(seed, stream, "scored", flush=True)
    scores = {(k, step): json.loads((folder(k) / f"scores_{step}.json").read_text())["values"]
              for k in keys() for step in steps_of(k[1])}  # fmt: skip
    gate = json.loads((ROOT / "results/phase1/live_seed=1000.json").read_text())["scores"]
    OUT.write_text("\n".join(report(scores, float(np.mean(gate["sft@final"]["task"])))) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
