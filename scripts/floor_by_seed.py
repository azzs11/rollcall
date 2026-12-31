"""How much does the shortest pause resolved depend on one seed or one starting step?

Exploratory, after a fresh review of decision 46. It leaves out each seed in turn, reads each
starting step alone, and counts the decoy pay that stays on during a pause. It reads stored scores
and logs, trains nothing and changes no verdict.

    uv run python scripts/floor_by_seed.py
"""

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forgetting as fg  # noqa: E402
import group_pilot as gp  # noqa: E402
import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402

OUT = ROOT / "results/floor_by_seed.md"
B = "D1"


def nudge_falls(scores: rc.Scores, n: int, places, matched: bool, seed: int) -> list[float]:
    """The nudge's falls behind one length's floor. The two floors pool them as their scripts do."""
    out = []
    for p in places:
        t = rc.read_at(f"{n}_from_{p}")
        run = ln.NUDGE_OF[p] if matched else "nudged"
        out.append(gp.fall(scores[run, seed, t], scores["original", seed, t], B))
    return out


def floor(scores: rc.Scores, n: int, places, matched: bool, seeds) -> float:
    x = [v for s in seeds for v in nudge_falls(scores, n, places, matched, s)]
    return float(np.sqrt(np.mean(np.square(x))))


def readings(scores: rc.Scores, places, matched: bool, seeds) -> dict[int, dict]:
    out = {}
    for n in rc.LENGTHS:
        names = tuple(f"{n}_from_{p}" for p in places)
        skip = frozenset((name, s) for name in names for s in rc.SEEDS if s not in seeds)
        out[n] = rc.read(rc.pairs(scores, B, names, skip), floor(scores, n, places, matched, seeds))
    return out


def answer(said: dict[int, dict]) -> str:
    return gp.step_word(gp.shortest({n: r["resolved"] for n, r in said.items()}))


def cell(r: dict) -> str:
    m = r["mean"]
    return (f"{m['mean']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}] against {r['floor']:.4f}, "
            f"{'yes' if r['resolved'] else 'no'}")  # fmt: skip


def report(scores: rc.Scores) -> list[str]:
    lines = ["<!-- written by scripts/floor_by_seed.py; never edited by hand -->",
             "# What the shortest pause for D1 rests on", "",
             "**Exploratory, looked at after decision 46's result. No verdict changes.** The coded "
             "floor nudges at step 100 for every pause. The floor as defined in docs/resolution.md "
             "belongs to the step where training is changed, so it nudges where the pause starts. "
             "Each cell is the mean drop, its floor and whether it is resolved."]  # fmt: skip
    kinds = (("the coded floor", False), ("the floor as defined", True))
    for title, matched in kinds:
        lines += ["", f"## With {title}", "",
                  "| pairs used | 1 step | 2 steps | 5 steps | shortest pause resolved |",
                  "|---|---|---|---|---|"]  # fmt: skip
        rows = [("all", rc.PLACES, rc.SEEDS)]
        rows += [(f"from step {p} alone", (p,), rc.SEEDS) for p in rc.PLACES]
        rows += [(f"without seed {x}", rc.PLACES, tuple(s for s in rc.SEEDS if s != x))
                 for x in rc.SEEDS]  # fmt: skip
        for name, places, seeds in rows:
            said = readings(scores, places, matched, seeds)
            cells = " | ".join(cell(said[n]) for n in (1, 2, 5))
            lines.append(f"| {name} | {cells} | {answer(said)} |")
    lines += ["", "## Does the drop grow with each longer pause?", "",
              "| pauses compared | longer minus shorter |", "|---|---|"]  # fmt: skip
    for a, b in pairwise(rc.LENGTHS):
        short, long = (rc.pairs(scores, B, rc.places(n)) for n in (a, b))
        m = gp.mean_drop([[y - x for x, y in zip(*g, strict=True)]
                          for g in zip(short, long, strict=True)])  # fmt: skip
        assert m is not None
        lines.append(f"| {b} against {a} steps | {m['mean']:+.4f} [{m['low']:+.4f}, "
                     f"{m['high']:+.4f}] |")  # fmt: skip
    lines += ["", "## Each seed's share of the squared floor", "",
              "| seed | " + " | ".join(f"{k}, {n} step{'s' * (n > 1)}" for k in ("coded", "defined")
                                       for n in (1, 2, 5)) + " |",
              "|---" * 7 + "|"]  # fmt: skip
    for s in rc.SEEDS:
        share = []
        for _, matched in kinds:
            for n in (1, 2, 5):
                square = {x: sum(np.square(nudge_falls(scores, n, rc.PLACES, matched, x)))
                          for x in rc.SEEDS}  # fmt: skip
                share.append(f"{square[s] / sum(square.values()):.0%}")
        lines.append(f"| {s} | " + " | ".join(share) + " |")
    return lines


def decoy_pay() -> list[str]:
    """Bonus paid in the paused steps, against what the original paid in the same steps."""
    from rollcall.logs.store import RolloutStore

    lines = ["", "## Pay left during a pause", "",
             "A pause takes out L's and D1's pay. The blind decoys, paid without regard to either "
             "habit, stay on. Totals over eight seeds, for decision 46's pauses and then "
             "decision 45's.", "",
             "| pause | paid in the original | still paid in the pause | share left |",
             "|---|---|---|---|"]  # fmt: skip
    rows = [(rc, name, first, n, name.replace("_", " ")) for name, (first, n) in rc.PAUSES.items()]
    rows += [(fg, f"span_{p}", p, 10, f"decision 45, 10 from {p}") for p in rc.PLACES]
    for batch, name, first, n, title in rows:
        paid = [sum(sum(RolloutStore(batch.folder(run, s) / "rollouts").read(t).bonus)
                    for s in batch.SEEDS for t in range(first, first + n))
                for run in ("original", name)]  # fmt: skip
        lines.append(f"| {title} | {paid[0]:.2f} | {paid[1]:.2f} | {paid[1] / paid[0]:.0%} |")
    return lines


def main() -> int:
    OUT.write_text("\n".join(report(ln.stored()) + decoy_pay()) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
