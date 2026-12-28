"""How many paired live runs it takes to resolve an effect of a given size (docs/resolution.md)

Sizes are in units of the noise floor, the sd of one paired difference with nothing removed. Trains
nothing.

    uv run python scripts/reruns_needed.py
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402

OUT = ROOT / "results/reruns_needed.md"
SIZES = (5, 4, 3, 2, 1.5, 1, 0.75, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001)
POWERS = (0.8, 0.9)
CONFIDENCE = 0.95


def chance(size: float, runs: int, confidence: float = CONFIDENCE) -> float:
    """How often the two-sided t interval of `runs` paired differences lies wholly above zero."""
    from scipy import stats

    bar = stats.t.ppf((1 + confidence) / 2, runs - 1)
    return float(stats.nct.sf(bar, runs - 1, size * math.sqrt(runs)))


def runs_needed(size: float, power: float = 0.8, confidence: float = CONFIDENCE) -> int:
    """The fewest paired differences that resolve an effect of `size` floors with this power."""
    from scipy import stats

    z = stats.norm.ppf((1 + confidence) / 2) + stats.norm.ppf(power)
    plain = (z / size) ** 2
    if plain > 5000:  # the t correction is under one part in a thousand here
        return math.ceil(plain)
    n = max(2, math.floor(plain))  # the t interval is wider, so this many are never too many
    while chance(size, n, confidence) < power:
        n += 1
    return n


def main() -> int:
    from group_pilot_power import FRESH, READ, STUDY, WINDOW, level

    from rollcall.logs.store import RolloutStore

    lines = ["<!-- written by scripts/reruns_needed.py; never edited by hand -->",
             "# Paired runs needed to resolve an effect", "",
             "One paired run is a changed run and its reference on the same random draws. Resolved "
             f"means the {CONFIDENCE:.0%} t interval of the mean difference lies above zero. "
             "Sizes are in noise floors. Effects are taken as the same in every pair; if they "
             "differ from seed to seed, more runs are needed.", "",
             "| effect, in floors | " + " | ".join(f"{p:.0%} of the time" for p in POWERS) + " |",
             "|---|" + "---|" * len(POWERS)]  # fmt: skip
    lines += [f"| {s:g} | " + " | ".join(f"{runs_needed(s, p):,}" for p in POWERS) + " |"
              for s in SIZES]  # fmt: skip

    def values(path: Path) -> dict:
        return json.loads(path.read_text())["values"]

    scores = {k: values(gp.RUNS / k[1] / f"seed={k[0]}/stream={k[2]}/scores_{READ}.json")
              for k in gp.keys()}  # fmt: skip
    lines += ["", "## With the floor measured here", "",
              f"Floors are decision 39's, after step {READ - 1}. The 70-step row is measured. The "
              "rows below it spread decision 35's whole effect evenly over what was paid, which is "
              "an assumption, so they are estimates.", "",
              "| unit | behavior | effect | in floors | paired runs, 80% |",
              "|---|---|---|---|---|"]  # fmt: skip
    for b in gp.BEHAVIORS:
        noise = gp.floor(gp.drops(scores, b, "jitter", set()))["sd"]
        measured = gp.mean_drop(gp.drops(scores, b, "span_70", set()))
        assert measured is not None
        whole = sum(level(STUDY / "combined", s, READ, b) - level(STUDY / f"{b}_off", s, READ, b)
                    for s in FRESH) / len(FRESH)  # fmt: skip
        sql = f"select count(*) n from rollouts where list_contains(flagged, '{b}')"
        paid = sum(RolloutStore(STUDY / f"combined/seed={s}/rollouts").query(sql)
                   .to_pylist()[0]["n"] for s in FRESH) / len(FRESH)  # fmt: skip
        units = {"70 steps, 100 to 169 (measured)": measured["mean"],
                 "10 steps (even share)": whole * 10 / WINDOW,
                 "1 step (even share)": whole / WINDOW,
                 "1 paid rollout (even share)": whole / paid}  # fmt: skip
        lines += [f"| {u} | {b} | {e:.2g} | {e / noise:.2g} | {runs_needed(e / noise):,} |"
                  for u, e in units.items()]  # fmt: skip
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
