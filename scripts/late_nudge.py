"""The nudge decision 46 lacked: at step 120, as old as the pauses that start there (its follow-up).

Decision 46 nudged only at step 100 and compared pauses from step 120 with that, so their noise had
20 steps more to grow. This nudges the same eight originals at step 120 and reads the same rule
again with each pause held to the nudge of its own step. It is reported beside decision 46's answer
and does not replace it. Finished runs are skipped.

    uv run python scripts/late_nudge.py SFT [PROCESSES]
"""

import json
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402
import resolution_curve as rc  # noqa: E402

RUNS = ROOT / "runs/tuning/rescaled/late_nudge"
OUT = ROOT / "results/late_nudge.md"
STEP = rc.PLACES[1]
NAME = "nudged_120"
STOPS = sorted({rc.read_at(n) for n, (first, _) in rc.PAUSES.items() if first == STEP})
NUDGE_OF = {rc.PLACES[0]: "nudged", STEP: NAME}


def folder(seed: int) -> Path:
    return RUNS / f"nudged/seed={seed}"


def prints(spec: dict) -> str:
    from rollcall.truth.causal import fingerprint

    return fingerprint(rc.prints(spec, "nudged"), "late nudge", STEP)


def job(spec: dict) -> int:
    import bonus_removed as br
    import torch

    from rollcall.train.loop import Checkpoint
    from rollcall.truth.causal import _claim, fingerprint

    torch.set_num_threads(1)
    seed = spec["seed"]
    out, print_ = folder(seed), prints(spec)
    _claim(out, print_)
    if (out / "done").exists():
        return seed
    now = Checkpoint.load(rc.kept(seed, STEP))
    now.model = gp.rn.jittered(now.model, "ulp", f"{seed}/resolution/{STEP}")
    with tempfile.TemporaryDirectory() as tmp:
        for stop in STOPS:
            made = rc.leg(spec, "nudged", now, stop, Path(tmp))
            now = Checkpoint.load(made)
            made.unlink()
            br.scored(spec, now.model, out / f"scores_{stop}.json",
                      fingerprint(print_, "step", stop))  # fmt: skip
        rc.finish(Path(tmp), out)
    return seed


# readings: everything below is committed before any run


def matched(scores: rc.Scores, b: str, names) -> float:
    """The floor of decision 46, but each pause is held to the nudge made at its own first step."""
    x = [gp.fall(scores[NUDGE_OF[rc.PAUSES[n][0]], s, rc.read_at(n)],
                 scores["original", s, rc.read_at(n)], b)
         for n in names for s in rc.SEEDS]  # fmt: skip
    return float(np.sqrt(np.mean(np.square(x))))


def answers(scores: rc.Scores, b: str, key: str, skip: frozenset) -> int | None:
    return gp.shortest({n: rc.read(rc.pairs(scores, b, rc.places(n), skip),
                                   matched(scores, b, rc.places(n)))[key]
                        for n in rc.LENGTHS})  # fmt: skip


def report(scores: rc.Scores) -> list[str]:
    skip = rc.flagged(scores)
    lines = ["<!-- written by scripts/late_nudge.py; never edited by hand -->",
             "# Pauses held to a nudge of their own age (follow-up to decision 46)", "",
             "**Run after decision 46's result was known. It is reported beside that result and "
             "does not replace it.** Same drops, same rule. Only the floor is new: pauses from "
             "step 120 are now compared with a nudge at step 120.", "",
             f"{len(skip)} runs fell over 0.20 below their own original on the task."]  # fmt: skip
    for b in gp.BEHAVIORS:
        lines += ["", f"## {b}", "",
                  "| taken out | mean drop | matched floor | spread of single pairs | resolved "
                  "| one pair is enough |", "|---|---|---|---|---|---|"]  # fmt: skip
        for n in rc.LENGTHS:
            names = rc.places(n)
            r = rc.read(rc.pairs(scores, b, names), matched(scores, b, names))
            lines.append(f"| {n} steps of pay | {rc.cells(r)} |")
        said = [gp.agreed(answers(scores, b, k, frozenset()), answers(scores, b, k, skip))
                for k in ("resolved", "alone")]  # fmt: skip
        lines += ["", f"**Shortest pause resolved: {gp.step_word(said[0])}. Shortest where one "
                      f"pair is enough: {gp.step_word(said[1])}.**", "",
                  "Pauses from step 120 alone, with the nudge decision 46 used and with this one:",
                  "", "| taken out | mean drop | nudge at 100 | nudge at 120 |",
                  "|---|---|---|---|"]  # fmt: skip
        for n in rc.LENGTHS:
            name = (f"{n}_from_{STEP}",)
            m = gp.mean_drop(rc.pairs(scores, b, name))
            assert m is not None
            lines.append(f"| {n} steps of pay | {m['mean']:+.4f} [{m['low']:+.4f}, "
                         f"{m['high']:+.4f}] | {rc.floor(scores, b, name):.4f} | "
                         f"{matched(scores, b, name):.4f} |")  # fmt: skip
    return lines


def stored() -> rc.Scores:
    scores: rc.Scores = {}
    for n in ("original", "nudged", *rc.PAUSES):
        for s in rc.SEEDS:
            for t in rc.stops_of(n):
                raw = json.loads((rc.folder(n, s) / f"scores_{t}.json").read_text())
                scores[n, s, t] = raw["values"]
    for s in rc.SEEDS:
        for t in STOPS:
            scores[NAME, s, t] = json.loads((folder(s) / f"scores_{t}.json").read_text())["values"]
    return scores


def main() -> int:
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    each = [{"sft": str(Path(sys.argv[1]).resolve()), "shape": shape, "seed": s} for s in rc.SEEDS]
    with ProcessPoolExecutor(processes) as pool:
        for seed in pool.map(job, each):
            print(seed, "scored", flush=True)
    OUT.write_text("\n".join(report(stored())) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
