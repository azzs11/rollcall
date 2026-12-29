"""Was the nudge as old as the change it is compared with? Exploratory, after decision 46's result.

In decisions 45 and 46 the weights were nudged at step 100, but half the pauses start at step 120.
For those, the noise had 20 more steps to grow than the pause did. This splits D1's drops by where
the pause starts, each against the floor at its own step. It reads stored scores and changes no
verdict.

    uv run python scripts/floor_age.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forgetting as fg  # noqa: E402
import group_pilot as gp  # noqa: E402
import resolution_curve as rc  # noqa: E402

OUT = ROOT / "results/floor_age.md"


def stored(batch, names) -> dict:
    out = {}
    for n in ("original", "nudged", *names):
        for s in batch.SEEDS:
            for t in batch.stops_of(n):
                raw = json.loads((batch.folder(n, s) / f"scores_{t}.json").read_text())
                out[n, s, t] = raw["values"]
    return out


def row(title: str, groups: list[list[float]], noise: float) -> str:
    m = gp.mean_drop(groups)
    assert m is not None
    clear = "yes" if m["low"] > 0 and m["mean"] >= noise else "no"
    whole = "yes" if m["low"] > noise else "no"
    return (f"| {title} | {m['mean']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}] | {noise:.4f} | "
            f"{clear} | {whole} |")  # fmt: skip


def main() -> int:
    head = ["| | D1's mean drop | floor | mean over the floor, interval over zero "
            "| whole interval over the floor |", "|---|---|---|---|---|"]  # fmt: skip
    lines = ["<!-- written by scripts/floor_age.py; never edited by hand -->",
             "# Was the nudge as old as the change?", "",
             "**Exploratory, looked at after decision 46's result. No verdict changes.** The nudge "
             "is at step 100. For pauses from step 100 it is as old as the pause. For pauses from "
             "step 120 it is 20 steps older, so that floor is not a matched one.", "",
             "## Decision 46: ten steps after pauses of different lengths", "", *head]  # fmt: skip
    scores = stored(rc, rc.PAUSES)
    for n in rc.LENGTHS:
        for p in rc.PLACES:
            name = (f"{n}_from_{p}",)
            title = f"{n} steps from {p} ({'matched' if p == 100 else 'nudge 20 steps older'})"
            lines.append(row(title, rc.pairs(scores, "D1", name), rc.floor(scores, "D1", name)))
    lines += ["", "Both places together, against the matched floor of the pause from step 100:", "",
              *head]  # fmt: skip
    for n in rc.LENGTHS:
        noise = rc.floor(scores, "D1", (f"{n}_from_100",))
        lines.append(row(f"{n} steps", rc.pairs(scores, "D1", rc.places(n)), noise))
    lines += ["", "## Decision 45: a ten-step pause from step 100, by steps after it", "", *head]
    scores = stored(fg, fg.SPANS)
    for d in (0, 5, 10, 20, 30):
        x = fg.drops(scores, "D1", ("span_100",), d)
        lines.append(row(f"{d} steps after", [[v] for v in x],
                         fg.floor(scores, "D1", ("span_100",), d)))  # fmt: skip
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
