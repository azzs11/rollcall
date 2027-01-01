"""The shortest pause in pay that one pair of runs can show (W9, decision 51).

Fresh seeds, in two batches with one verdict. From each original, on the same draws: L's and D1's
pay out for 1 to 20 steps from step 100 or 120, and one rounding-sized nudge at each of those
steps. Everything is read ten steps after the last step it changed. Finished runs are skipped.

    uv run python scripts/edge.py SFT BATCH [PROCESSES]    # batch 1, then batch 2
    uv run python scripts/edge.py --controls
"""

import json
import re
import shutil
import sys
import tempfile
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import drift  # noqa: E402
import fading as fd  # noqa: E402
import group_pilot as gp  # noqa: E402
import resolution_curve as rc  # noqa: E402

from rollcall.floor import noise_floor  # noqa: E402

SEEDS = tuple(tomllib.loads((ROOT / "configs/seeds.toml").read_text())["edge"])
BATCHES = {1: SEEDS[:16], 2: SEEDS[16:]}
LENGTHS, PLACES, DELAY = (1, 2, 3, 4, 5, 7, 10, 20), (100, 120), 10
PAUSES = {f"{n}_from_{p}": (p, n) for n in LENGTHS for p in PLACES}
NUDGES = {f"nudged_{p}": p for p in PLACES}
COPIES = (*PAUSES, *NUDGES)
RUNS = ROOT / "runs/tuning/rescaled/edge"
OUT, INTERIM = ROOT / "results/edge.md", ROOT / "results/edge_interim.md"
CONTROLS = ROOT / "results/edge_controls.md"
Scores = dict[tuple[str, int, int], dict]  # run, seed, checkpoint
NONE: frozenset = frozenset()


def read_at(name: str) -> int:
    first, n = PAUSES[name]
    return first + n + DELAY


def stops_of(name: str) -> list[int]:
    """The checkpoints a run is scored at. A nudge is read wherever a pause from its step is."""
    return sorted({read_at(n) for n, (p, _) in PAUSES.items()
                   if name in (n, "original", f"nudged_{p}")})  # fmt: skip


def folder(name: str, seed: int) -> Path:
    return RUNS / name / f"seed={seed}"


def kept(seed: int, step: int) -> Path:
    return RUNS / f"starts/seed={seed}/step={step:06d}.pt"


def settings(seed: int, stop: int, name: str):
    cfg = gp.settings(seed, stop).model_copy(update={"checkpoint_every": stop})
    return rc.without_pay(cfg, *PAUSES[name]) if name in PAUSES else cfg


def prints(spec: dict, name: str) -> str:
    import hashlib

    from rollcall.lang.tokenizer import load
    from rollcall.train.arms import arm
    from rollcall.truth.causal import fingerprint, run_print

    sft = hashlib.sha256(Path(spec["sft"]).read_bytes()).hexdigest()
    full = run_print(arm("combined", spec["seed"], gp.rn.rd.TABLE), sft, spec["shape"], load())
    made = settings(spec["seed"], gp.END, name).model_dump()
    return fingerprint(full, "edge", name, made)


def leg(spec: dict, name: str, start, stop: int, work: Path) -> Path:
    from rollcall.train.loop import checkpoint_path

    gp.train(spec, settings(spec["seed"], stop, name), start, work, None)
    return checkpoint_path(work, stop)


def one_run(spec: dict, name: str) -> None:
    """The original from step 0, or a copy from the original's checkpoint."""
    import bonus_removed as br

    from rollcall.logs.store import RolloutStore
    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, fingerprint

    seed = spec["seed"]
    out, print_ = folder(name, seed), prints(spec, name)
    _claim(out, print_)
    if (out / "done").exists():
        return
    first = {**NUDGES, **{k: p for k, (p, _) in PAUSES.items()}}.get(name)
    now = None if first is None else Checkpoint.load(kept(seed, first))
    if name in NUDGES:
        now.model = gp.rn.jittered(now.model, "ulp", f"{seed}/edge/{first}")
    with tempfile.TemporaryDirectory() as tmp:
        for stop in sorted({*stops_of(name), *(PLACES if first is None else ())}):
            made = leg(spec, name, now, stop, Path(tmp))
            now = Checkpoint.load(made)
            if first is None and stop in PLACES:
                kept(seed, stop).parent.mkdir(parents=True, exist_ok=True)
                part = kept(seed, stop).with_suffix(".tmp")
                shutil.copyfile(made, part)
                part.replace(kept(seed, stop))
            made.unlink()
            if stop in stops_of(name):
                br.scored(spec, now.model, out / f"scores_{stop}.json",
                          fingerprint(print_, "step", stop))  # fmt: skip
        if name in PAUSES:
            mine, logged = (RolloutStore(p / "rollouts").read(first).response
                            for p in (Path(tmp), folder("original", seed)))  # fmt: skip
            if mine != logged:
                raise ValueError(f"{out}: step {first} is not the logged one")
        rc.finish(Path(tmp), out)


def one_seed(spec: dict) -> int:
    """A seed's original, a check that it repeats exactly, and its copies. The two checkpoints the
    copies start from are deleted at the end."""
    import torch

    from rollcall.train.loop import Checkpoint

    torch.set_num_threads(1)
    seed = spec["seed"]
    top = RUNS / f"seeds/seed={seed}"
    if (top / "done").exists():
        return seed
    one_run(spec, "original")
    with tempfile.TemporaryDirectory() as tmp:
        made = leg(spec, "original", Checkpoint.load(kept(seed, PLACES[0])), PLACES[1], Path(tmp))
        if made.read_bytes() != kept(seed, PLACES[1]).read_bytes():
            raise ValueError(f"seed {seed}: steps 100 to 119 don't repeat, so nothing more is run")
    for name in COPIES:
        one_run(spec, name)
    top.mkdir(parents=True, exist_ok=True)
    (top / "done").write_text("")
    shutil.rmtree(kept(seed, PLACES[0]).parent)
    return seed


# readings: everything below is committed before any run


def drop(scores: Scores, name: str, seed: int, at: int, b: str) -> float:
    return gp.fall(scores[name, seed, at], scores["original", seed, at], b)


def read(scores: Scores, b: str, n: int, seeds, places=PLACES, skip: frozenset = NONE) -> dict:
    """One length. `resolved` is docs/resolution.md's rule with the floor as that page defines it;
    `alone` also asks that the mean is at least the spread of single pairs."""
    names = [f"{n}_from_{p}" for p in places]
    left = [s for s in seeds if not any((name, s) in skip for name in names)]
    groups = [[drop(scores, name, s, read_at(name), b) for name in names] for s in left]
    pieces = [(p, p + n + DELAY) for p in places]
    nudged = {(s, p, at): [drop(scores, f"nudged_{p}", s, at, b)]
              for s in left for p, at in pieces}  # fmt: skip
    return rc.read(groups, noise_floor(nudged, pieces, left) if left else float("nan"))


def edge(scores: Scores, b: str, key: str, seeds, places=PLACES, skip: frozenset = NONE):
    """From 20 steps down, the last length to pass before one fails. None if 20 fails."""
    return gp.shortest({n: read(scores, b, n, seeds, places, skip)[key] for n in LENGTHS})


def flagged(scores: Scores) -> frozenset:
    """Copies over 0.20 below their own original on the task where they are read."""
    return frozenset((n, s) for (n, s, t), v in scores.items() if n in PAUSES
                     and gp.broken(gp.fall(v, scores["original", s, t], "task")))  # fmt: skip


def about(n) -> str:
    return "no edge" if n is None else n if isinstance(n, str) else f"about {n} step{'s' * (n > 1)}"


def odds() -> tuple[str, str]:
    """How often 32 seeds name the exact length, and it or the next one tested, from the controls
    file. The result is never given without these."""
    row = re.search(rf"^\| as decision 46 measured \| \S+ \| {len(SEEDS)} \| (\S+) \| (\S+) \|",
                    CONTROLS.read_text(), re.M)  # fmt: skip
    if row is None:
        raise ValueError("results/edge_controls.md has no row to quote")
    return row[1], row[2]


def report(scores: Scores, sft: float) -> list[str]:
    """All 32 seeds give the edge. Fewer give the drops alone, marked interim."""
    seeds = sorted({s for _, s, _ in scores})
    whole, skip = set(seeds) == set(SEEDS), flagged(scores)
    hurt = sum(sft - min(float(np.mean(scores["original", s, t]["task"]))
                         for t in stops_of("original")) > drift.LIMIT for s in seeds)  # fmt: skip
    lines = ["<!-- written by scripts/edge.py; never edited by hand -->",
             "# The shortest pause one pair of runs can show. Damaged early (W9, decision 51)", "",
             *([] if whole else [f"**Interim: {len(seeds)} of {len(SEEDS)} seeds. No edge is read "
                                 "until all have run.**", ""]),
             f"**Damaged early: {hurt} of {len(seeds)} originals were over 0.05 below the starting "
             "policy's task score at a step read here.** L's and D1's pay is out from step 100 or "
             "120, then back. Everything is read ten steps after the last step it changed. A drop "
             "is the original minus the copy, on the same draws. "
             f"{len(skip)} copies were over 0.20 below their original on the task."]  # fmt: skip
    for b in ("D1", "L", "N"):
        role = {"D1": "judged", "L": "not expected to have an edge", "N": "never paid"}[b]
        lines += ["", f"## {b}: {role}", "", "| pause | mean drop | nudge floor | spread of single "
                  "pairs |" + " resolved | one pair is enough |" * whole,
                  "|---|---|---|---|" + "---|---|" * whole]  # fmt: skip
        for n in LENGTHS:
            cells = rc.cells(read(scores, b, n, seeds)).split(" | ")
            word = f"{n} step{'s' * (n > 1)}"
            lines.append(f"| {word} | " + " | ".join(cells if whole else cells[:3]) + " |")
        if not whole or b == "N":
            continue
        said = {k: gp.agreed(edge(scores, b, k, seeds), edge(scores, b, k, seeds, skip=skip))
                for k in ("alone", "resolved")}  # fmt: skip
        out = Counter(about(edge(scores, b, "alone", [s for s in seeds if s != x])) for x in seeds)
        lines += ["", f"**Shortest pause one pair can show: {about(said['alone'])}.**"]
        if b == "D1":
            exact, near = odds()
            lines += ["", f"Read it as \"about\". At the drops decision 46 measured, {len(SEEDS)} "
                      f"seeds name the exact length {exact} of the time, and it or the next length "
                      f"tested {near} (results/edge_controls.md)."]  # fmt: skip
        lines += ["", "- With each seed left out in turn: "
                  + ", ".join(f"{k} ({v} of {len(seeds)})" for k, v in out.most_common())
                  + ". Reported only; it voids nothing.",
                  *(f"- From step {p} alone: {about(edge(scores, b, 'alone', seeds, (p,)))}."
                    for p in PLACES),
                  f"- Shortest pause resolved on average: {about(said['resolved'])}. This gets "
                  "easier to pass with every seed added, so it says as much about the number of "
                  "seeds as about training."]  # fmt: skip
    return lines


# the chances of a right answer


def measured() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """From decision 46's runs, for D1: mean drop and seed spread by length and place, one real
    nudge by seed, length and place, and how neighbouring lengths move together. Lengths it didn't
    have are interpolated; their nudge is the one read nearest."""
    import late_nudge as ln

    scores = ln.stored()
    had = sorted(n for n in rc.LENGTHS if n <= LENGTHS[-1])

    def gap(name: str, s: int, at: int) -> float:
        return gp.fall(scores[name, s, at], scores["original", s, at], "D1")

    x = np.array([[[gap(f"{n}_from_{p}", s, p + n + DELAY) for p in PLACES] for n in had]
                  for s in rc.SEEDS])  # fmt: skip
    mean, sd = x.mean(0), x.std(0, ddof=1)
    z = (x - mean) / sd
    tied = float(np.mean([np.corrcoef(z[:, i, p], z[:, i + 1, p])[0, 1]
                          for i in range(len(had) - 1) for p in (0, 1)]))  # fmt: skip
    close = {n: min(had, key=lambda m: abs(m - n)) for n in LENGTHS}
    nudge = np.array([[[gap(ln.NUDGE_OF[p], s, p + close[n] + DELAY) for p in PLACES]
                       for n in LENGTHS] for s in rc.SEEDS])  # fmt: skip
    wide = [np.array([[np.interp(n, had, y[:, p]) for p in (0, 1)] for n in LENGTHS])
            for y in (mean, sd)]  # fmt: skip
    return wide[0], wide[1], nudge, tied


def passes(x: np.ndarray, nudge: np.ndarray) -> dict[str, np.ndarray]:
    """`read`'s rule for all lengths at once. Both arrays are seed, length, place."""
    from scipy import stats

    each = x.mean(2)
    mean, n = each.mean(0), len(x)
    low = mean - stats.t.ppf(0.975, n - 1) * each.std(0, ddof=1) / n**0.5
    ok = (low > 0) & (mean >= np.sqrt(np.square(nudge).mean((0, 2))))
    return {"resolved": ok, "alone": ok & (mean >= np.swapaxes(x, 0, 1).reshape(
        len(LENGTHS), -1).std(1, ddof=1))}  # fmt: skip


def last(ok) -> int | None:
    return gp.shortest(dict(zip(LENGTHS, map(bool, ok), strict=True)))


def controls(studies: int = 4000, swaps: int = 400) -> list[str]:
    mean, sd, nudge, tied = measured()
    size = np.array(LENGTHS)[:, None]
    cases = {"as decision 46 measured": mean, "drops a third larger": mean * 4 / 3,
             "drops half as large": mean / 2, "nothing under 5 steps": np.where(size < 5, 0, mean),
             "no effect at all": mean * 0}  # fmt: skip
    k = np.arange(len(LENGTHS))
    mix = np.linalg.cholesky(tied ** np.abs(k[:, None] - k))
    rng = np.random.default_rng(51)
    lines = ["<!-- written by scripts/edge.py --controls; never edited by hand -->",
             "# Controls for W9's edge (decision 51)", "",
             f"{studies} made-up studies a row, two starts a seed. Drops and spreads are D1's in "
             "decision 46, with 3, 4 and 7 steps interpolated. Each made-up seed has one nudge at "
             "each start, drawn from decision 46's eight real ones, so the floor carries the noise "
             "of a single nudge. The true edge is what endless seeds would say. \"Near\" is the "
             "true edge or a length tested next to it.", "",
             "| if the truth is | true edge | seeds | exact | near | average rule says 1 step | "
             "one seed changes the answer |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, true in cases.items():
        pooled = np.sqrt(np.square(sd).mean(1) + true.var(1))
        real = last(true.mean(1) >= pooled)
        for n in (len(BATCHES[1]), len(SEEDS)):
            hit = near = one = moved = 0
            for i in range(studies):
                x = true + sd * np.einsum("ij,sjp->sip", mix, rng.normal(size=(n, len(k), 2)))
                each = np.stack([nudge[rng.integers(0, len(nudge), n), :, p] for p in (0, 1)], 2)
                ok = passes(x, each)
                got = last(ok["alone"])
                hit += got == real
                near += got == real or (None not in (got, real) and abs(
                    LENGTHS.index(got) - LENGTHS.index(real)) == 1)  # fmt: skip
                one += last(ok["resolved"]) == 1
                if i < swaps:
                    moved += any(last(passes(np.delete(x, j, 0), np.delete(each, j, 0))["alone"])
                                 != got for j in range(n))  # fmt: skip
            lines.append(
                f"| {name} | {real or 'none'} | {n} | {hit / studies:.0%} | "
                f"{near / studies:.0%} | {one / studies:.0%} | {moved / swaps:.0%} |"
            )
    return lines


def main() -> int:
    if "--controls" in sys.argv:
        CONTROLS.write_text("\n".join(controls()) + "\n")
        print(CONTROLS.read_text())
        return 0
    batch = int(sys.argv[2])
    processes = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    # two checkpoints kept and two in flight a process, and 5 GB for the Mac
    need = 5 + 0.077 * 4 * processes
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    if not fd.same_setup(common):
        print(f"{sys.argv[1]} isn't the policy decision 45 started from: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        for seed in pool.map(one_seed, [{**common, "seed": s} for s in BATCHES[batch]]):
            print(seed, "done", flush=True)
    # batch 2 alone is never read: it is there to be added to batch 1
    ready = [s for s in SEEDS if (RUNS / f"seeds/seed={s}/done").exists()]
    if set(ready) not in (set(BATCHES[1]), set(SEEDS)):
        print("not read: batch 1 has to be whole, and batch 2 whole or not begun")
        return 0
    scores: Scores = {
        (n, s, t): json.loads((folder(n, s) / f"scores_{t}.json").read_text())["values"]
        for n in ("original", *COPIES) for s in ready for t in stops_of(n)}  # fmt: skip
    gate = json.loads((ROOT / "results/phase1/live_seed=1000.json").read_text())["scores"]
    out = OUT if len(ready) == len(SEEDS) else INTERIM
    out.write_text("\n".join(report(scores, float(np.mean(gate["sft@final"]["task"])))) + "\n")
    print(out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
