"""The placebo check: does any drop rule find an effect on N, which was never paid?

Taking N's pay away is no test here, because N has none and the rerun would be a null rerun. What
can be tested is the outcome: every live batch took pay from L or D1 and also scored N. A rule that
often resolves N is finding damage or noise, not the pay. It reads stored scores and trains nothing.

    uv run python scripts/placebo.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forgetting as fg  # noqa: E402
import group_pilot as gp  # noqa: E402
import late_nudge as ln  # noqa: E402
import resolution_curve as rc  # noqa: E402

OUT = ROOT / "results/placebo.md"
PLACEBO = "N"
NOMINAL = 0.025  # of a 95% interval lying wholly above zero by chance


def values(path: Path) -> dict:
    return json.loads(path.read_text())["values"]


def readings(b: str = PLACEBO) -> list[dict]:
    """Every pay removal read for behavior `b`, by section 1 of docs/resolution.md: the interval
    above zero and the mean at least the batch's own floor. Decision 35 had no floor."""
    out = []

    def add(batch: str, what: str, groups: list[list[float]], floor: float | None) -> None:
        m = gp.mean_drop(groups)
        assert m is not None, (batch, what)
        found = m["low"] > 0 and (floor is None or m["mean"] >= floor)
        out.append({"batch": batch, "what": what, **m, "floor": floor, "resolved": found})

    for step in (170, 200):
        full = {s: values(gp.STUDY / f"combined/seed={s}/scores_{step}.json") for s in gp.SEEDS}
        for run in ("both_off", "L_off", "D1_off"):
            x = [[gp.fall(values(gp.STUDY / f"{run}/seed={s}/scores_{step}.json"), full[s], b)]
                 for s in gp.SEEDS]  # fmt: skip
            add("35", f"{run} at {step - 1}", x, None)
        got = {(s, kind, k): values(gp.RUNS / f"{kind}/seed={s}/stream={k}/scores_{step}.json")
               for s in gp.SEEDS
               for kind in ("reference", "jitter", *(f"span_{n}" for n in gp.SPANS))
               for k in range(1, gp.STREAMS[kind] + 1)}  # fmt: skip
        floor = gp.floor(gp.drops(got, b, "jitter", set()))["sd"]
        for n in gp.SPANS:
            add("39", f"{n} steps at {step - 1}", gp.drops(got, b, f"span_{n}", set()), floor)
    fade = {(n, s, t): values(fg.folder(n, s) / f"scores_{t}.json")
            for n in ("original", "nudged", *fg.PAUSES) for s in fg.SEEDS
            for t in fg.stops_of(n)}  # fmt: skip
    for d in fg.DELAYS:
        add("45", f"10 steps, {d} after", [[v] for v in fg.drops(fade, b, fg.SPANS, d)],
            fg.floor(fade, b, fg.SPANS, d))  # fmt: skip
    curve = ln.stored()
    for n in rc.LENGTHS:
        add("46", f"{n} steps, {rc.DELAY} after", rc.pairs(curve, b, rc.places(n)),
            rc.floor(curve, b, rc.places(n)))  # fmt: skip
    return out


def report(rows: list[dict], real: list[dict]) -> list[str]:
    hits, seen = (sum(r["resolved"] for r in x) for x in (rows, real))
    up = sum(r["high"] < 0 for r in rows)
    lines = ["<!-- written by scripts/placebo.py; never edited by hand -->",
             "# The placebo: N, which was never paid", "",
             f"**{hits} of {len(rows)} readings resolve a drop in N.** The same readings resolve "
             f"D1 {seen} times. If every reading stood alone, chance alone would give up to about "
             f"{NOMINAL * len(rows):.1f}. They don't: lengths and delays share seeds and "
             f"originals. In {up} of them N rises, with the whole interval on that side of zero.",
             "", "All of them are read by section 1 of docs/resolution.md, so decision 45's rows "
             "here use an easier rule than its own.", "",
             "N was never paid, so its own pay can't be taken away. This asks whether taking L's "
             "and D1's pay away moves it. The largest is the upper end of the interval: how "
             "big a drop in N the data still allow.", "",
             "| decision | pay taken out | N's drop | floor | resolved | largest allowed |",
             "|---" * 6 + "|"]  # fmt: skip
    for r in rows:
        floor = "none used" if r["floor"] is None else f"{r['floor']:.4f}"
        lines.append(f"| {r['batch']} | {r['what']} | {r['mean']:+.4f} [{r['low']:+.4f}, "
                     f"{r['high']:+.4f}] | {floor} | {'YES' if r['resolved'] else 'no'} "
                     f"| {max(r['high'], 0):.4f} |")  # fmt: skip
    return lines


def main() -> int:
    OUT.write_text("\n".join(report(readings(), readings("D1"))) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
