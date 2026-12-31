"""How small a drop could the pause experiments have missed? L's detection limit, D1's beside it.

Exploratory, worked out after decisions 45 and 46 were read. It reads stored scores, trains nothing
and changes no verdict. "Not resolved" can mean there was no drop or that the design was too weak to
see one. This says how big a drop would have been found 80% of the time, and how big a drop the data
still allow.

    uv run python scripts/detection_limit.py
"""

import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forgetting as fg  # noqa: E402
import group_pilot as gp  # noqa: E402
import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402

OUT = ROOT / "results/detection_limit.md"
POWER = 0.8
MORE = 16  # the seeds planned for the edge between 1 and 5 steps


def chance(drop: float, spread: float, floor: float, seeds: int) -> float:
    """How often the rule of docs/resolution.md resolves a true `drop`: the 95% t interval over
    seeds is above zero and the mean is at least the floor. `spread` is between seeds' means. The
    mean and the spread of normal values are independent, so this averages over the spread seen."""
    q = (np.arange(2000) + 0.5) / 2000
    seen = spread * np.sqrt(stats.chi2.ppf(q, seeds - 1) / (seeds - 1))
    bar = np.maximum(floor, stats.t.ppf(0.975, seeds - 1) * seen / math.sqrt(seeds))
    return float(np.mean(stats.norm.sf(bar, drop, spread / math.sqrt(seeds))))


def limit(spread: float, floor: float, seeds: int, power: float = POWER) -> float:
    """The smallest true drop resolved with this power."""
    top = floor + 20 * spread
    return float(optimize.brentq(lambda d: chance(d, spread, floor, seeds) - power, 0, top))


def around(spread: float, seeds: int) -> tuple[float, float]:
    """A 95% interval for the spread itself, which few seeds pin down only loosely."""
    low, high = (spread * math.sqrt((seeds - 1) / stats.chi2.ppf(q, seeds - 1))
                 for q in (0.975, 0.025))  # fmt: skip
    return low, high


def row(name: str, x: list[float], floor: float, more: bool) -> str:
    m = gp.mean_drop([[v] for v in x])
    assert m is not None
    sd, n = float(np.std(x, ddof=1)), len(x)
    low, high = (limit(s, floor, n) for s in around(sd, n))
    allowed = f"{m['high']:.4f}" if m["high"] > 0 else "none"
    cells = [name, f"{m['mean']:+.4f}", f"{floor:.4f}",
             f"{limit(sd, floor, n):.4f} ({low:.4f} to {high:.4f})", allowed]  # fmt: skip
    if more:
        cells.append(f"{limit(sd, floor, MORE):.4f}")
    return "| " + " | ".join(cells) + " |"


def matched(scores: rc.Scores, b: str, n: int) -> float:
    """The floor as docs/resolution.md defines it: a nudge where each pause starts."""
    x = [gp.fall(scores[ln.NUDGE_OF[p], s, t], scores["original", s, t], b)
         for p in rc.PLACES for s in rc.SEEDS for t in [rc.read_at(f"{n}_from_{p}")]]  # fmt: skip
    return float(np.sqrt(np.mean(np.square(x))))


def report(curve: rc.Scores, fade: fg.Scores) -> list[str]:
    lines = ["<!-- written by scripts/detection_limit.py; never edited by hand -->",
             "# How small a drop would have been missed", "",
             "**Exploratory, worked out after decisions 45 and 46 were read. No verdict changes.** "
             f"The limit is the smallest true drop the rule finds {POWER:.0%} of the time, taking "
             "the spread measured between eight seeds as the true one. The range beside it "
             "uses the ends of that spread's own 95% interval. The largest drop allowed is the "
             "upper end of the drop's 95% interval: a bigger one doesn't fit the data. "
             "Both treat seeds as normal, and L's 2 to 10 steps rest on one seed far from the rest "
             "(2207). "
             "\"None\" means the whole interval is a rise."]  # fmt: skip
    for title, floor in (("the coded floor", lambda b, n: rc.floor(curve, b, rc.places(n))),
                         ("the floor as defined", lambda b, n: matched(curve, b, n))):  # fmt: skip
        for b in ("L", "D1"):
            lines += ["", f"## {b} by length of pause, ten steps after, with {title}", "",
                      "| pause | measured drop | floor | smallest drop found "
                      f"| largest drop allowed | smallest found with {MORE} seeds |",
                      "|---" * 6 + "|"]  # fmt: skip
            for n in rc.LENGTHS:
                x = [float(np.mean(g)) for g in rc.pairs(curve, b, rc.places(n))]
                lines.append(row(f"{n} step{'s' * (n > 1)}", x, floor(b, n), True))
    lines += ["", "## L by delay, after a ten-step pause (decision 45's seeds)", "",
              "Read here with the same rule as above, not with decision 45's stricter one.", "",
              "| steps after | measured drop | floor | smallest drop found "
              "| largest drop allowed |",
              "|---" * 5 + "|"]  # fmt: skip
    for d in fg.DELAYS:
        lines.append(row(str(d), fg.drops(fade, "L", fg.SPANS, d),
                         fg.floor(fade, "L", fg.SPANS, d), False))  # fmt: skip
    return lines


def faded() -> fg.Scores:
    """Decision 45's stored scores."""
    import json

    return {(n, s, t): json.loads((fg.folder(n, s) / f"scores_{t}.json").read_text())["values"]
            for n in ("original", "nudged", *fg.PAUSES) for s in fg.SEEDS
            for t in fg.stops_of(n)}  # fmt: skip


def main() -> int:
    OUT.write_text("\n".join(report(ln.stored(), faded())) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
