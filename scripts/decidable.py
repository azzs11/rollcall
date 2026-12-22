"""Which true single-rerun reliabilities A1's budget can tell apart from 0.3.

Akchhya's ruling (decision 12) asks the analysis plan to state the decidable range before any test
seed runs. This simulates the truth design in configs/budget.toml (seeds x rollouts per seed x
reruns, ten checkpoint steps per seed) and reads off, for each true reliability, how often the 95%
interval lies wholly below 0.3, wholly above it, or straddles it. Intervals resample whole steps,
as the report does. Two things the design cannot know in advance are varied: how heavy-tailed the
truth is, and how much of the stable signal is shared by rollouts at one step. One dev seed is run
too, since Phase 2's curves come from one seed per design.

Writes results/decidable_range.md. Never typed by hand.
"""

import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from rollcall.evaluate.reliability import split_half, variance_components

ROOT = Path(__file__).parents[1]
THRESHOLD = 0.3
TRUE = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5)
STEPS = 10


def draw(kind: str, rng: np.random.Generator, shape) -> np.ndarray:
    if kind == "gaussian":
        return rng.standard_normal(shape)
    return rng.standard_t(3, shape) / np.sqrt(3)


def simulate(args: tuple) -> tuple:
    kind, shared, seeds, items, reruns, true, rep = args
    rng = np.random.default_rng(rep)
    steps = np.repeat(np.arange(seeds * STEPS), items // STEPS)
    n = len(steps)
    # unit signal variance, split between a step-level part and an item-level part
    signal = np.sqrt(shared) * draw(kind, rng, seeds * STEPS)[steps] + np.sqrt(1 - shared) * draw(
        kind, rng, n
    )
    truth = signal[:, None] + np.sqrt((1 - true) / true) * draw(kind, rng, (n, reruns))
    out = []
    for fit in (
        split_half(truth, splits=30, boot=200, seed=rep, clusters=steps),
        variance_components(truth, boot=200, seed=rep, clusters=steps),
    ):
        low, high = fit.interval
        out.append((high < THRESHOLD, low > THRESHOLD, low <= true <= high))
    return (kind, shared, seeds, true), out


def main(reps: int = 60) -> None:
    budget = tomllib.loads((ROOT / "configs/budget.toml").read_text())["truth"]["rollout"]
    items, reruns = budget["rollouts_per_seed"], budget["reruns"]
    designs = [(budget["seeds"], "planned"), (1, "one dev seed")]
    jobs = [
        (kind, shared, seeds, items, reruns, true, rep)
        for kind, shared, (seeds, _), true, rep in product(
            ("gaussian", "student t, 3 df"), (0.0, 0.3), designs, TRUE, range(reps)
        )
    ]
    tally: dict = {}
    with ProcessPoolExecutor(6) as pool:
        for key, out in pool.map(simulate, jobs, chunksize=4):
            tally.setdefault(key, []).append(out)

    lines = [
        "<!-- written by scripts/decidable.py; never edited by hand -->",
        f"{reps} simulations per row; {items} rollouts per seed, {reruns} reruns, {STEPS} steps per"
        f" seed; 95% intervals resample whole steps. 'below' and 'above' are the shares of"
        f" simulations whose interval lies wholly below or above {THRESHOLD}; 'covers' is the share"
        " containing the true value. Split-half / variance components.",
        "",
    ]
    for (seeds, label), kind, shared in product(
        designs, ("gaussian", "student t, 3 df"), (0.0, 0.3)
    ):
        lines += [
            f"### {label} ({seeds} x {items} items), {kind}, step-shared signal {shared}",
            "",
            "| true | below | above | covers |",
            "|---|---|---|---|",
        ]
        for true in TRUE:
            got = np.array(tally[(kind, shared, seeds, true)], dtype=float)  # reps x 2 x 3
            cell = [" / ".join(f"{got[:, e, c].mean():.0%}" for e in (0, 1)) for c in (0, 1, 2)]
            lines.append(f"| {true} | {cell[0]} | {cell[1]} | {cell[2]} |")
        lines.append("")
    (ROOT / "results/decidable_range.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
