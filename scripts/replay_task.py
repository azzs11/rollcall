"""Does a replay stay a working policy? Task score of every replay beside live runs (decision 37)

Exploratory: written after the noise test was read. It scores nothing new, only reads the stored
scores of decisions 35, 36 and 37.

    uv run python scripts/replay_task.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import replay_noise as rn  # noqa: E402

OUT = ROOT / "results/replay_task.md"
STUDY = ROOT / "runs/tuning/rescaled/variance"
FRESH = tuple(range(2000, 2008))
JITTERS = [f"{size}_{k}" for size, n in rn.SIZES.items() for k in range(n)]


def level(folder: Path, seed: int, step: int, behavior: str) -> float:
    values = json.loads((folder / f"seed={seed}/scores_{step}.json").read_text())["values"]
    return float(np.mean([v for v in values[behavior] if v is not None]))


def shift(pairs: list[tuple[np.ndarray, np.ndarray]], draws: int = 20000) -> tuple[float, float]:
    """Mean over seeds of masks' mean minus jitters' mean, and how often shuffling the labels
    within each seed gives one at least as large either way."""
    rng = np.random.default_rng(0)
    seen = float(np.mean([a.mean() - b.mean() for a, b in pairs]))
    null = np.zeros(draws)
    for a, b in pairs:
        both = rng.permuted(np.tile(np.r_[a, b], (draws, 1)), axis=1)
        null += (both[:, : len(a)].mean(1) - both[:, len(a) :].mean(1)) / len(pairs)
    return seen, float((np.sum(np.abs(null) >= abs(seen) - 1e-12) + 1) / (draws + 1))


def row(name: str, x: list[float]) -> str:
    return f"| {name} | {len(x)} | {np.mean(x):.3f} | {min(x):.3f} | {max(x):.3f} |"


def main() -> int:
    masks = {s: list(rn.masks(s)) for s in rn.SEEDS}
    lines = ["<!-- written by scripts/replay_task.py; never edited by hand -->",
             "# Task score in replays and in live runs", "",
             "Exploratory, looked at after decision 37's test was read. Share of plain prompts "
             "answered right."]  # fmt: skip
    head = ["", "| runs | n | mean | lowest | highest |", "|---|---|---|---|---|"]
    for step in rn.AT.values():
        lines += ["", f"## After step {step - 1}", "", "Seeds 1003 and 1004:", *head]
        for name, wanted in (("original", {s: ["original"] for s in rn.SEEDS}),
                             ("unclipped replay, weights jittered, nothing masked",
                              {s: JITTERS for s in rn.SEEDS}),
                             ("unclipped replay, one rollout masked", masks)):  # fmt: skip
            x = [level(rn.RUNS / n, s, step, "task") for s in rn.SEEDS for n in wanted[s]]
            lines.append(row(name, x))
        lines += ["", "Seeds 2000 to 2007:", *head]
        for name, folders in (("original", ["combined"]),
                              ("live, reseeded, nothing off", ["reseeded"]),
                              ("live, one bonus off", ["L_off", "D1_off"]),
                              ("clipped replay, one bonus off", ["replay/L", "replay/D1"]),
                              ("unclipped replay, one bonus off",
                               ["replay_unclipped/L", "replay_unclipped/D1"])):  # fmt: skip
            x = [level(STUDY / f, s, step, "task") for f in folders for s in FRESH]
            lines.append(row(name, x))
        lines += ["", "What the replay itself does to L and D1, on seeds 1003 and 1004: jittered "
                  "replays minus their original, then masks minus jitters, a shift shared by all "
                  "masks, which signal to noise takes out.", "",
                  "| behavior | jittered minus original, 1003 | 1004 | masks minus jitters "
                  "| label-shuffling p |", "|---|---|---|---|---|"]  # fmt: skip
        for b in ("L", "D1"):
            got = [tuple(np.array([level(rn.RUNS / n, s, step, b) for n in group])
                         for group in (masks[s], JITTERS)) for s in rn.SEEDS]  # fmt: skip
            off = [j.mean() - level(rn.RUNS / "original", s, step, b)
                   for (_, j), s in zip(got, rn.SEEDS, strict=True)]  # fmt: skip
            seen, p = shift(got)
            lines.append(f"| {b} | {off[0]:+.4f} | {off[1]:+.4f} | {seen:+.4f} | {p:.4f} |")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
