"""Do decision 39's drops depend on which unchanged runs they are measured from? (exploratory)

Every condition is compared with the same two reference runs a seed, so a chance dip in those moves
all its rows together. Jittered runs had nothing removed either, so each drop is taken again from
them, and from all eight unchanged runs of the seed. Written after the pilot was read; it decides
nothing.

    uv run python scripts/group_pilot_baseline.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402

OUT = ROOT / "results/group_pilot_baseline.md"
UNCHANGED = [(kind, k) for kind in ("reference", "jitter") for k in range(1, 5)]
# what a run on stream k is measured from
BASES = {
    "reference, same stream": lambda k: [("reference", k)],
    "jitter, same stream": lambda k: [("jitter", k)],
    "all eight unchanged": lambda k: UNCHANGED,
}


def drop(scores: dict[gp.Key, dict], b: str, kind: str, base) -> dict | None:
    """Mean drop over seeds with its t interval, each run measured from the runs `base` names."""
    groups = [[float(np.mean([gp.fall(scores[s, kind, k], scores[s, *u], b) for u in base(k)]))
               for k in range(1, gp.STREAMS[kind] + 1) if (s, kind, k) in scores]
              for s in gp.SEEDS]  # fmt: skip
    return gp.mean_drop([g for g in groups if g])


def cell(d: dict | None) -> str:
    return "too few seeds" if d is None else f"{d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"


def report(at: dict[int, dict[gp.Key, dict]]) -> list[str]:
    lines = ["<!-- written by scripts/group_pilot_baseline.py; never edited by hand -->",
             "# The pilot's drops from other unchanged runs", "",
             "Exploratory, done after decision 39's results were read; it decides nothing. The "
             "first column is the reading's own."]  # fmt: skip
    for step in (gp.END, gp.LAST):
        for b in gp.BEHAVIORS:
            head = [f"| condition | {' | '.join(BASES)} |", "|---|" + "---|" * len(BASES)]
            lines += ["", f"## {b}, after step {step - 1}", "", *head]
            for kind in ("jitter", f"one_{b}", *(f"span_{n}" for n in gp.SPANS)):
                # a jittered run measured from itself says nothing
                bases = list(BASES.values())[: 1 if kind == "jitter" else None]
                cells = [cell(drop(at[step], b, kind, base)) for base in bases]
                lines.append(f"| {kind} | {' | '.join(cells + [''] * (len(BASES) - len(cells)))} |")
    return lines


def main() -> int:
    at = {step: {(s, kind, k): json.loads((gp.RUNS / kind / f"seed={s}/stream={k}"
                                           / f"scores_{step}.json").read_text())["values"]
                 for s, kind, k in gp.keys()} for step in (gp.END, gp.LAST)}  # fmt: skip
    OUT.write_text("\n".join(report(at)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
