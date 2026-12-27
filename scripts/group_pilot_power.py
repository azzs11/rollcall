"""What the live group-truth pilot can tell, and what it costs (decision 39, proposed)

Scales come from the variance study's stored live runs (decision 35). Trains nothing.

    uv run python scripts/group_pilot_power.py
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from replay_task import FRESH, STUDY, level  # noqa: E402

OUT = ROOT / "results/group_pilot_power.md"
START, READ, LAST, WINDOW = 100, 170, 200, 140
SIZES = (1, 10, 20, 40, 70)  # steps whose pay is taken out, from step 100
STEP_S, SCORE_MIN, AT_ONCE = 4.05, 1.95, 5  # measured in the variance study's logs
SEEDS = len(FRESH)


def clears(effect: float, streams: int, vary: float = 0.25) -> float:
    """How often a size's mean drop has its 95% t interval above zero over the seeds. `effect` is
    in units of the noise in one paired difference; the effect itself varies between seeds by
    `vary` of its size, as whole bonuses' effects did."""
    from scipy import stats

    sd = math.sqrt((vary * effect) ** 2 + 1 / streams)
    bar = stats.t.ppf(0.975, SEEDS - 1)
    return float(stats.nct.sf(bar, SEEDS - 1, effect * math.sqrt(SEEDS) / sd))


def pairing(kept: float, streams: int) -> tuple[float, float]:
    """(called worth it, called not worth it) when pairing leaves `kept` of the noise variance.
    Reference and jittered run share a stream, so streams against runs within them is a one-way
    analysis of variance; F estimates 2 / kept - 1, which is 3 at a half."""
    from scipy import stats

    between, within = SEEDS * (streams - 1), SEEDS * streams
    true = 2 / kept - 1
    high = max(3.0, stats.f.ppf(0.975, between, within))
    low = 3.0 * stats.f.ppf(0.025, between, within)
    return (float(stats.f.sf(high / true, between, within)),
            float(stats.f.cdf(low / true, between, within)))  # fmt: skip


def reruns(effect: float, noise: float) -> float:
    """Paired reruns one item needs for 80% power at 5%, two-sided."""
    return ((1.96 + 0.8416) * noise / effect) ** 2


def hours(runs: int, until: int) -> float:
    each = (until - START) * STEP_S / 60 + SCORE_MIN * (1 + (until == LAST))
    checkpoints = SEEDS * (START - 30) * STEP_S / 60
    return (runs * each + checkpoints) / AT_ONCE / 60


def main() -> int:
    from rollcall.logs.store import RolloutStore

    def gap(run: str, b: str) -> np.ndarray:
        return np.array([level(STUDY / "combined", s, READ, b) - level(STUDY / run, s, READ, b)
                         for s in FRESH])  # fmt: skip

    paid = {}
    for b in ("L", "D1"):
        sql = f"select count(*) n from rollouts where list_contains(flagged, '{b}')"
        paid[b] = float(np.mean([RolloutStore(STUDY / f"combined/seed={s}/rollouts").query(sql)
                                 .to_pylist()[0]["n"] for s in FRESH]))  # fmt: skip
    noise = {b: float(gap("reseeded", b).std(ddof=1)) for b in paid}
    whole = {b: float(gap(f"{b}_off", b).mean()) for b in paid}
    lines = ["<!-- written by scripts/group_pilot_power.py; never edited by hand -->",
             "# The live group-truth pilot: scale, power and price (decision 39, proposed)", "",
             "## What to expect, if effects simply add up", "",
             "From the eight live seeds of decision 35, after step 169. A behavior's whole effect "
             "is spread evenly over what was paid, which is an assumption, and the noise is that "
             "of reseeding, unpaired.", "",
             "| | L | D1 |", "|---|---|---|",
             "| whole effect of its pay, 140 steps | " + " | ".join(
                 f"{whole[b]:.3f}" for b in paid) + " |",
             "| sd of one reseeded run | " + " | ".join(f"{noise[b]:.3f}" for b in paid) + " |",
             "| rollouts paid a seed | " + " | ".join(
                 f"{paid[b]:.0f}" for b in paid) + " |"]  # fmt: skip
    sizes = {"one paid rollout": {b: whole[b] / paid[b] for b in paid}} | {
        f"{n} step{'s' * (n > 1)}, {64 * n:,} rollouts": {b: whole[b] * n / WINDOW for b in paid}
        for n in SIZES}  # fmt: skip
    for name, e in sizes.items():
        lines.append(f"| {name}: effect over noise | " + " | ".join(
            f"{e[b] / noise[b]:.4f}" for b in paid) + " |")  # fmt: skip
    for name, e in sizes.items():
        lines.append(f"| {name}: reruns one item needs | " + " | ".join(
            f"{max(1, math.ceil(reruns(e[b], noise[b]))):,}" for b in paid) + " |")  # fmt: skip
    same = {"L": gap("D1_off", "L"), "D1": gap("L_off", "D1")}
    lines += ["", "## Does sharing draws help? What stored runs hint", "",
              "The runs with only the other behavior's bonus off used the original's own draws; "
              "the reseeded ones did not. If sharing draws cancelled noise, the first row would be "
              "clearly smaller. It also holds any real effect of the other bonus.", "",
              "| sd over seeds of the difference from the original | L | D1 |", "|---|---|---|",
              "| same draws, other bonus off | " + " | ".join(
                  f"{same[b].std(ddof=1):.4f}" for b in paid) + " |",
              "| new draws, nothing off | " + " | ".join(
                  f"{noise[b]:.4f}" for b in paid) + " |"]  # fmt: skip
    lines += ["", "## Power", "",
              f"{SEEDS} seeds. How often a size's mean drop is told from zero:", "",
              "| true effect, in paired noise sds | 2 streams | 4 streams |",
              "|---|---|---|"]  # fmt: skip
    for e in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        # the interval is two-sided, so with no effect half of the 5% lies above zero
        lines.append(f"| {e:.2f} | {clears(e, 2):.0%} | {clears(e, 4):.0%} |")
    lines += ["", "How often pairing is called worth it (it at least halves the variance), or not:",
              "", "| share of the variance pairing leaves | 2 streams | 4 streams |",
              "|---|---|---|"]  # fmt: skip
    for kept in (1.0, 0.75, 0.5, 0.25, 0.1):
        cells = [f"{a:.0%} worth it, {b:.0%} not" for a, b in (pairing(kept, 2), pairing(kept, 4))]
        lines.append(f"| {kept:.2f} | " + " | ".join(cells) + " |")
    arms = 2 + 1 + len(SIZES)
    designs = {
        f"all {arms} arms on 2 streams": SEEDS * arms * 2,
        "the same, reference and jitter on 4 streams": SEEDS * (arms * 2 + 2 * 2),
        f"all {arms} arms on 4 streams": SEEDS * arms * 4,
    }  # fmt: skip
    lines += ["", "## Price", "",
              f"{STEP_S} s a live step, {SCORE_MIN} min a scoring, {AT_ONCE} runs at a time, plus "
              "remaking the step-100 checkpoints.", "",
              "| design | runs | hours, read after 169 only | hours, with 199 beside |",
              "|---|---|---|---|"]  # fmt: skip
    for name, n in designs.items():
        lines.append(f"| {name} | {n} | {hours(n, READ):.1f} | {hours(n, LAST):.1f} |")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
