"""Can live runs show whether a behavior's cause is spread evenly over the paid steps? (P1's design)

Pay is taken out for one span of steps 100 to 169 at a time and the drops compared between spans.
The noise and the 70-step effect are the pilot's (decision 39). Trains nothing.

    uv run python scripts/span_spread_power.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402

OUT = ROOT / "results/span_spread_power.md"
STEPS = gp.END - gp.START
SIX = "7 spans of 10, first 6 tested"  # P1 as ruled: the last span has no paid recovery
DESIGNS = {"7 spans of 10": 7, SIX: 7, "3 spans of 23 or 24": 3, "2 spans of 35": 2}
STREAMS = (1, 2, 4, 8)  # runs per seed and span
SEEDS, STUDIES, VARY, AT_ONCE = 8, 2000, 0.25, 5
RUN_MIN = STEPS * 4.05 / 60 + 1.95  # a live step and one scoring, as priced for the pilot


def shares(where: str, rng) -> np.ndarray:
    """How a 70-step effect is laid over its steps."""
    e = np.zeros(STEPS)
    if where == "even":
        e[:] = 1
    elif where == "last 30 steps":
        e[-30:] = 1
    else:
        n = round(STEPS * (0.2 if "20%" in where else 0.05))
        if "block" in where:
            at = rng.integers(STEPS - n + 1)
            e[at : at + n] = 1
        else:
            e[rng.choice(STEPS, n, replace=False)] = 1
    return e / e.sum()


PLACES = ("even", "20% of steps, one block", "5% of steps, one block", "20% of steps, scattered",
          "5% of steps, scattered", "last 30 steps")  # fmt: skip


def detects(y: np.ndarray) -> bool:
    """F test for a difference between spans, seeds as blocks. `y` is seeds x spans x streams. A
    seed's reference is the same for all its spans, so it drops out with the seed's mean."""
    from scipy import stats

    s, k, n = y.shape
    y = y - y.mean((1, 2), keepdims=True)
    spans = y.mean((0, 2))
    between = s * n * float((spans**2).sum()) / (k - 1)
    df = s * k * n - s - (k - 1)
    within = float(((y - spans[None, :, None]) ** 2).sum()) / df
    return between / within > stats.f.ppf(0.95, k - 1, df)


def power(
    effect: float, noise: float, spans: int, streams: int, where: str, tested: int | None = None
) -> float:
    """`noise` is the sd of one paired difference, so a single run carries it over root two. Only
    the first `tested` spans go into the test; a cause in the others is out of its sight."""
    rng, hits = np.random.default_rng(0), 0
    for _ in range(STUDIES):
        parts = np.array([p.sum() for p in np.array_split(shares(where, rng), spans)])
        parts = parts[:tested]
        size = effect * (1 + VARY * rng.normal(size=(SEEDS, 1, 1)))
        y = (
            size * parts[None, :, None]
            + rng.normal(size=(SEEDS, len(parts), streams)) * noise / 2**0.5
        )
        hits += detects(y)
    return hits / STUDIES


def main() -> int:
    scores = {k: json.loads((gp.RUNS / k[1] / f"seed={k[0]}/stream={k[2]}/scores_{gp.END}.json")
                            .read_text())["values"] for k in gp.keys()}  # fmt: skip
    lines = ["<!-- written by scripts/span_spread_power.py; never edited by hand -->",
             "# Can we see where in the window the cause sits?", "",
             f"Pay taken out for one span of steps {gp.START} to {gp.END - 1} at a time, on "
             f"{SEEDS} seeds. Each entry is how often an F test at 5% finds a difference between "
             "spans, if spans' effects add up to the pilot's 70-step effect. The even column "
             f"should read about 5%. Effects vary between seeds by {VARY:.0%}. Hours are "
             f"for {AT_ONCE} runs at a time, references not counted.", "",
             "**Too optimistic for spans read at different steps.** This assumes one reference a "
             "seed, read once, whose noise cancels between spans. P1 reads each span at its own "
             "step, so it doesn't. Use results/span_spread_controls.md for P1."]  # fmt: skip
    for b in gp.BEHAVIORS:
        noise = gp.floor(gp.drops(scores, b, "jitter", set()))["sd"]
        whole = gp.mean_drop(gp.drops(scores, b, "span_70", set()))
        assert whole is not None
        lines += ["", f"## {b}: 70-step effect {whole['mean']:.3f}, noise {noise:.3f}", "",
                  "| design | runs | hours | " + " | ".join(PLACES) + " |",
                  "|---|---|---|" + "---|" * len(PLACES)]  # fmt: skip
        for name, spans in DESIGNS.items():
            for n in STREAMS:
                runs, tested = SEEDS * spans * n, 6 if name == SIX else None
                cells = [f"{power(whole['mean'], noise, spans, n, w, tested):.0%}" for w in PLACES]
                lines.append(f"| {name} | {runs} | {runs * RUN_MIN / AT_ONCE / 60:.1f} | "
                             + " | ".join(cells) + " |")  # fmt: skip
    lines += ["", "## What the pilot already hints", "",
              "Spans that started at step 100 and had pay again afterwards, against an even share "
              "of the 70-step effect.", "",
              "| behavior | span | even share | measured drop |", "|---|---|---|---|"]  # fmt: skip
    for b in gp.BEHAVIORS:
        whole = gp.mean_drop(gp.drops(scores, b, "span_70", set()))
        assert whole is not None
        for n in (10, 20, 40):
            d = gp.mean_drop(gp.drops(scores, b, f"span_{n}", set()))
            assert d is not None
            lines.append(f"| {b} | {n} steps | {whole['mean'] * n / STEPS:+.3f} | {d['mean']:+.3f} "
                         f"[{d['low']:+.3f}, {d['high']:+.3f}] |")  # fmt: skip
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
