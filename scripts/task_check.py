"""The task check of decision 38, on every counterfactual run scored so far (decisions 29 to 37).

Each run is compared with the original it was continued or replayed from, on the same prompts.
Reads stored scores and trains nothing.

    uv run python scripts/task_check.py
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import replay_noise as rn  # noqa: E402

from rollcall.evaluate.validity import MEAN_DROP, RUN_DROP, broken, task_drops, valid  # noqa: E402

RESCALED = ROOT / "runs/tuning/rescaled"
STUDY, LADDER = RESCALED / "variance", RESCALED / "ladder"
FRESH = range(2000, 2008)
OUT = ROOT / "results/task_check.md"
Pair = tuple[Path, Path]


def task(path: Path) -> list[float]:
    return json.loads(path.read_text())["values"]["task"]


def replayed_from(run: Path, originals: list[Path]) -> Path:
    """The run whose logged rollouts a stored removal replayed. Its folder is named by a
    fingerprint, so the original is found by its own log: a replay trains on the same tokens."""
    from rollcall.logs.store import RolloutStore

    step = min(int(p.stem.split("=")[1]) for p in (run / "rollouts").glob("step=*.parquet"))

    def log(folder: Path) -> list:
        return [RolloutStore(folder / "rollouts").read(s).response for s in (step, 199)]

    mine = log(run)
    found = [o for o in originals if log(o) == mine]
    if len(found) != 1:
        raise ValueError(f"{run} matches {len(found)} originals")
    return found[0]


def removals(folder: Path) -> list[Pair]:
    out = []
    for run in sorted(folder.glob("removals/*/seed=*")):
        near = [p.parent for p in folder.glob(f"*/{run.name}/scores.json")]
        near = [p for p in near if (p / "rollouts").exists()]
        out.append((run / "scores.json", replayed_from(run, near) / "scores.json"))
    return out


def study(name: str, step: int) -> list[Pair]:
    return [(STUDY / name / f"seed={s}/scores_{step}.json",
             STUDY / f"combined/seed={s}/scores_{step}.json") for s in FRESH]  # fmt: skip


def tuning(folder: Path, step: int, names=None) -> list[Pair]:
    return [(folder / n / f"seed={s}/scores_{step}.json",
             rn.RUNS / f"original/seed={s}/scores_{step}.json")
            for s in rn.SEEDS for n in (names(s) if names else [""])]  # fmt: skip


def row(name: str, pairs: list[Pair]) -> tuple[str, list[float]]:
    levels = []
    for run, original in pairs:
        a, b = task(run), task(original)
        n = min(len(a), len(b))  # prompts are prefix-stable
        levels.append((float(np.mean(a[:n])), float(np.mean(b[:n]))))
    runs, originals = zip(*levels, strict=True)
    d = task_drops(runs, originals)
    said = "valid" if valid(d) else "**invalid**"
    strict = sum(x > 0.05 for x in d)
    text = (f"| {name} | {len(d)} | {np.mean(originals):.3f} | {np.mean(runs):.3f} "
            f"| {np.mean(d):+.3f} | {max(d):+.3f} | {strict} "
            f"| {sum(map(broken, d))} | {said} |")  # fmt: skip
    return text, d


def main() -> int:
    from scipy import stats

    head = ["", "| kind of run | runs | originals | task | mean drop | largest drop "
            f"| over 0.05 | over {RUN_DROP:.2f} | reading |", "|" + "---|" * 9]  # fmt: skip
    lines = ["<!-- written by scripts/task_check.py; never edited by hand -->",
             "# Task check on every counterfactual run so far (decision 38)", "",
             f"Drop is the matching original's task score minus the run's, on the same prompts. A "
             f"kind of run is invalid when its mean drop is over {MEAN_DROP:.2f}; a single run is "
             f"flagged when its own drop is over {RUN_DROP:.2f}. The limits were set after these "
             "scores had been seen."]  # fmt: skip
    drift = {}
    for step in rn.AT.values():
        lines += ["", f"## After step {step - 1}", *head]
        kinds = {
            "live, nothing off, reseeded (2000 to 2007)": study("reseeded", step),
            "live, L's bonus off (2000 to 2007)": study("L_off", step),
            "live, D1's bonus off (2000 to 2007)": study("D1_off", step),
            "live, both off (2000 to 2007)": study("both_off", step),
            "live, all four kinds (1003, 1004)": [
                p for n in ("reseeded", "L_off", "D1_off", "both_off")
                for p in tuning(LADDER / "live_bonus_off" / n, step)],
            "clipped replay, L's bonus off (decision 36)": study("replay/L", step),
            "clipped replay, D1's bonus off (decision 36)": study("replay/D1", step),
            "unclipped replay, L's bonus off (decision 36)": study("replay_unclipped/L", step),
            "unclipped replay, D1's bonus off (decision 36)": study("replay_unclipped/D1", step),
            "clipped replay, L's bonus off (decision 32)": tuning(
                LADDER / "bonus_removed/L", step),
            "clipped replay, D1's bonus off (decision 32)": tuning(
                LADDER / "bonus_removed/D1", step),
            "unclipped replay, jittered only (decision 37)": tuning(
                rn.RUNS, step, lambda _: [f"{z}_{k}" for z, n in rn.SIZES.items()
                                          for k in range(n)]),
            "unclipped replay, one rollout masked (decision 37)": tuning(
                rn.RUNS, step, lambda s: list(rn.masks(s))),
        }  # fmt: skip
        if step == 200:
            kinds |= {
                "clipped replay, removals on L's ladder (decisions 28 and 32)": removals(LADDER),
                "clipped replay, removals with D2 paid (decisions 28 and 29)": removals(
                    RESCALED / "decoy"),
            }  # fmt: skip
        for name, pairs in kinds.items():
            text, d = row(name, pairs)
            lines.append(text)
            if "nothing off" in name:
                drift[step] = d
    lines += ["", "## How far a live run falls with nothing removed", ""]
    for step, d in drift.items():
        reach = float(np.mean(d)) + float(stats.t.ppf(0.95, len(d) - 1)) * float(
            np.std(d, ddof=1)) * math.sqrt(1 + 1 / len(d))  # fmt: skip
        lines.append(f"- After step {step - 1}: sd {np.std(d, ddof=1):.3f}, largest drop "
                     f"{max(d):.3f}; one more reseeded run would fall by more than {reach:.3f} "
                     "one time in twenty.")  # fmt: skip
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
