"""Could truth over random halves of the paid steps rank attribution methods? (P2, decision 44)

Uses P1's measured spread over spans to work out the best correlation a perfect estimator could
reach against that truth. Trains nothing.

    uv run python scripts/subset_ceiling.py [--controls]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import group_pilot as gp  # noqa: E402
import span_spread as ss  # noqa: E402

SUBSETS, RUNS_EACH = 100, 2  # the 200 live runs the plan allows
GO = 0.5
OUT, CONTROLS = ROOT / "results/subset_ceiling.md", ROOT / "results/subset_ceiling_controls.md"


def squares(drops: np.ndarray) -> float:
    """The sum over spans of the squared true effect, from a seeds x spans table of mean drops.
    Noise alone would give a positive sum, so its share is taken off; never below zero."""
    noise = drops.var(0, ddof=1) / len(drops)
    return max(0.0, float((drops.mean(0) ** 2 - noise).sum()))


def ceiling(total: float, noise: float, within: float) -> float:
    """The correlation between a subset's true effect and its measured one. A step is in or out by
    a coin flip, so the true effect's variance is a quarter of the summed squares over steps.
    `within` is how many steps of a span carry its effect; `noise` is one pair's sd."""
    signal = total / within / 4
    return float(np.sqrt(signal / (signal + noise**2 / RUNS_EACH)))


def verdict(c: float) -> str:
    return "go" if c >= GO else "no go"


def interval(drops: np.ndarray, noise: float, within: float) -> tuple[float, float]:
    """95% interval for the ceiling, resampling seeds."""
    rng = np.random.default_rng(44)
    x = [ceiling(squares(drops[rng.integers(len(drops), size=len(drops))]), noise, within)
         for _ in range(4000)]  # fmt: skip
    low, high = np.percentile(x, [2.5, 97.5])
    return float(low), float(high)


def pilot_noise(b: str) -> tuple[float, float]:
    """One pair's sd, and the 70-step effect, after step 169 in the pilot."""
    scores = {k: json.loads((gp.RUNS / k[1] / f"seed={k[0]}/stream={k[2]}/scores_{gp.END}.json")
                            .read_text())["values"] for k in gp.keys()}  # fmt: skip
    whole = gp.mean_drop(gp.drops(scores, b, "span_70", set()))
    assert whole is not None
    return gp.floor(gp.drops(scores, b, "jitter", set()))["sd"], whole["mean"]


def controls(studies: int = 2000) -> list[str]:
    """How often the rule says go when the cause is even, and when it sits in one span."""
    rng = np.random.default_rng(44)
    lines = ["<!-- written by scripts/subset_ceiling.py --controls; never edited by hand -->",
             "# Controls for the subset rule (decision 44)", "",
             f"{studies} made-up versions of P1 each, with the pilot's effect and noise. 'True' is "
             "the ceiling if the effect were known exactly.", "",
             "| behavior | where the cause sits | true ceiling | says go |",
             "|---|---|---|---|"]  # fmt: skip
    n = len(ss.FIRST)
    for b in gp.BEHAVIORS:
        noise, whole = pilot_noise(b)
        for name, share in (("nowhere", np.zeros(n)), ("evenly over all spans", np.ones(n) / n),
                            ("half in one span", np.array([0.5] + [0.5 / (n - 1)] * (n - 1))),
                            ("all in one span", np.eye(n)[0])):  # fmt: skip
            true, hits = whole * share, 0
            for _ in range(studies):
                y = true + rng.normal(0, noise / ss.STREAMS**0.5, (len(gp.SEEDS), n))
                hits += ceiling(squares(y), noise, ss.LENGTH) >= GO
            real = ceiling(float((true**2).sum()), noise, ss.LENGTH)
            lines.append(f"| {b} | {name} | {real:.2f} | {hits / studies:.1%} |")
    return lines


def report(scores: dict) -> list[str]:
    lines = ["<!-- written by scripts/subset_ceiling.py; never edited by hand -->",
             "# Can truth over random halves of the steps rank methods? (decision 44)",
             "", f"The best correlation a perfect estimator could reach, on {SUBSETS} random "
             f"halves of steps {gp.START} to {gp.END - 1} with {RUNS_EACH} runs each, from "
             "P1's drops after step 169. The rule uses the first column. The last is "
             "the most it could be, "
             "if one step carried each span's whole effect; P1 can't see inside a span.", "",
             "| behavior | effect even inside a span | 95% interval | one step per span "
             "| reading |",
             "|---|---|---|---|---|"]  # fmt: skip
    for b in gp.BEHAVIORS:
        rows = ss.table(scores, b, True, set())
        drops = np.array([[np.mean([d for (s, _), f, d in rows if (s, f) == (seed, first)])
                           for first in ss.FIRST] for seed in gp.SEEDS])  # fmt: skip
        noise, _ = pilot_noise(b)
        c, top = (ceiling(squares(drops), noise, w) for w in (ss.LENGTH, 1))
        low, high = interval(drops, noise, ss.LENGTH)
        lines.append(f"| {b} | {c:.2f} | [{low:.2f}, {high:.2f}] | {top:.2f} | "
                     f"**{verdict(c)}** |")  # fmt: skip
    return lines


def main() -> int:
    if "--controls" in sys.argv:
        out, lines = CONTROLS, controls()
    else:
        scores = {}
        for k in ss.keys():
            for step in ss.steps_of(k[1]):
                raw = json.loads((ss.folder(k) / f"scores_{step}.json").read_text())
                scores[k, step] = raw["values"]
        out, lines = OUT, report(scores)
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
