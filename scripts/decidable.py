"""Which true single-rerun reliabilities A1's budget can tell apart from 0.3.

Akchhya's ruling (decision 12) asks the analysis plan to state the decidable range before any test
seed runs. This simulates the truth design in configs/budget.toml (seeds x rollouts per seed x
reruns, ten checkpoint steps per seed) and reads off, for each true reliability, how often the 95%
interval lies wholly below 0.3, wholly above it, or straddles it. Intervals resample whole steps,
as the report does. Two things the design cannot know in advance are varied: how heavy-tailed the
truth is, and how much of the stable signal is shared by rollouts at one step. One dev seed is run
too, since Phase 2's curves come from one seed per design.

Akchhya's A1 rule (22 Dec): A1 is supported only if both the rank split-half and the variance
components interval lie wholly below 0.3; if they disagree it is undecided. Before the analysis
plan is frozen, that joint rule must wrongly support A1 in at most 5% of runs at a true 0.3, with
Gaussian and heavy-tailed truth. The boundary section checks this with more runs than the
tables, and states the population rank reliability at each setting, since under heavy tails it is
not the variance ratio: the boundary that matters is where the smaller of the two estimands is 0.3.

Writes results/decidable_range.md. Never typed by hand.
"""

import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from rollcall.evaluate.reliability import rerun_pairs, split_half, variance_components

ROOT = Path(__file__).parents[1]
THRESHOLD = 0.3
TRUE = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5)
STEPS = 10
LIMIT = 0.05  # largest false-support rate Akchhya allows for the joint rule


def draw(kind: str, rng: np.random.Generator, shape) -> np.ndarray:
    if kind == "gaussian":
        return rng.standard_normal(shape)
    return rng.standard_t(3, shape) / np.sqrt(3)


def sample(kind, shared, true, groups, per_group, reruns, rng) -> np.ndarray:
    steps = np.repeat(np.arange(groups), per_group)
    n = len(steps)
    # unit signal variance, split between a step-level part and an item-level part
    signal = np.sqrt(shared) * draw(kind, rng, groups)[steps] + np.sqrt(1 - shared) * draw(
        kind, rng, n
    )
    return signal[:, None] + np.sqrt((1 - true) / true) * draw(kind, rng, (n, reruns))


def rank_reliability(kind: str, shared: float, true: float, n: int = 400_000) -> float:
    """Population single-rerun rank reliability, on the Pearson scale the split-half reports."""
    pair = sample(kind, shared, true, n // STEPS, STEPS, 2, np.random.default_rng(1))
    rho = spearmanr(pair[:, 0], pair[:, 1])[0]
    return float(2 * np.sin(np.pi * rho / 6))


def wilson_upper(hits: int, n: int, z: float = 1.96) -> float:
    p = hits / n
    return float(
        (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    )


ESTIMATORS = ("split-half", "variance components", "rerun pairs")
RULES = {"split-half + VC": (0, 1), "rerun pairs + VC": (2, 1)}
KINDS = ("gaussian", "student t, 3 df")


def simulate(args: tuple) -> tuple:
    kind, shared, seeds, items, reruns, true, rank_true, rep = args
    rng = np.random.default_rng(rep)
    steps = np.repeat(np.arange(seeds * STEPS), items // STEPS)
    truth = sample(kind, shared, true, seeds * STEPS, items // STEPS, reruns, rng)
    fits = (
        (split_half(truth, splits=30, boot=200, seed=rep, clusters=steps), rank_true),
        (variance_components(truth, boot=200, seed=rep, clusters=steps), true),
        (rerun_pairs(truth, boot=200, seed=rep, clusters=steps), rank_true),
    )
    out = []
    for fit, target in fits:
        low, high = fit.interval
        out.append((high < THRESHOLD, low > THRESHOLD, low <= target <= high))
    return (kind, shared, seeds, true), out


def joint(out, rule: tuple[int, int]) -> tuple[bool, bool]:
    """(supports A1, rejects A1): both intervals wholly below, or both wholly above."""
    a, b = rule
    return out[a][0] and out[b][0], out[a][1] and out[b][1]


def main(reps: int = 60, boundary_reps: int = 400) -> None:
    budget = tomllib.loads((ROOT / "configs/budget.toml").read_text())["truth"]["rollout"]
    items, reruns = budget["rollouts_per_seed"], budget["reruns"]
    designs = [(budget["seeds"], "planned"), (1, "one dev seed")]
    rank = {
        (kind, shared, true): rank_reliability(kind, shared, true)
        for kind, shared, true in product(KINDS, (0.0, 0.3), TRUE)
    }
    jobs = [
        (kind, shared, seeds, items, reruns, true, rank[(kind, shared, true)], rep)
        for kind, shared, (seeds, _), true, rep in product(
            KINDS, (0.0, 0.3), designs, TRUE, range(reps)
        )
    ]
    # the boundary runs use seeds the tables never use, so the two are independent checks
    edge = [
        (kind, shared, budget["seeds"], items, reruns, THRESHOLD,
         rank[(kind, shared, THRESHOLD)], 10_000 + rep)
        for kind, shared, rep in product(KINDS, (0.0, 0.3), range(boundary_reps))
    ]  # fmt: skip
    tally: dict = {}
    border: dict = {}
    with ProcessPoolExecutor(6) as pool:
        for key, out in pool.map(simulate, jobs, chunksize=4):
            tally.setdefault(key, []).append(out)
        for key, out in pool.map(simulate, edge, chunksize=4):
            border.setdefault(key, []).append(out)

    names = " / ".join(ESTIMATORS)
    lines = [
        "<!-- written by scripts/decidable.py; never edited by hand -->",
        f"{reps} simulations per row; {items} rollouts per seed, {reruns} reruns, {STEPS} steps per"
        f" seed; 95% intervals resample whole steps. 'below' and 'above' are the shares of"
        f" simulations whose interval lies wholly below or above {THRESHOLD}, for {names}, then"
        f" the joint rules {' / '.join(RULES)} (both intervals on the same side). 'covers' is the"
        " share containing the estimator's own estimand: the variance ratio for variance"
        " components, the population rank reliability (column 'rank') for the other two.",
        "",
    ]
    for (seeds, label), kind, shared in product(designs, KINDS, (0.0, 0.3)):
        lines += [
            f"### {label} ({seeds} x {items} items), {kind}, step-shared signal {shared}",
            "",
            "| variance ratio | rank | below | above | covers |",
            "|---|---|---|---|---|",
        ]
        for true in TRUE:
            runs = tally[(kind, shared, seeds, true)]
            got = np.array(runs, dtype=float)  # reps x estimators x (below, above, covers)
            rules = np.array([[joint(o, r) for r in RULES.values()] for o in runs], dtype=float)
            cell = [
                " / ".join(f"{got[:, e, c].mean():.0%}" for e in range(len(ESTIMATORS)))
                for c in (0, 1, 2)
            ]
            for c in (0, 1):
                cell[c] += " / " + " / ".join(f"{v:.0%}" for v in rules[:, :, c].mean(0))
            lines.append(
                f"| {true} | {rank[(kind, shared, true)]:.3f} | {cell[0]} | {cell[1]} | {cell[2]} |"
            )
        lines.append("")

    lines += [
        f"## Joint rules at the boundary, planned design ({budget['seeds']} x {items} items)",
        "",
        f"{boundary_reps} further simulations per row, variance ratio {THRESHOLD}. 'false support'"
        " is the share where both intervals of a rule lie wholly below the threshold. Under heavy"
        " tails the population rank reliability is above the variance ratio, so at a variance"
        f" ratio of {THRESHOLD} both estimands are at or above it and every 'support' is wrong."
        " Upper is a 95% Wilson bound. A rule passes a row if false support is at most"
        f" {LIMIT:.0%}.",
        "",
        "| truth | step-shared | rank reliability | alone: "
        + " / ".join(ESTIMATORS)
        + " | rule | false support | upper | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind, shared in product(KINDS, (0.0, 0.3)):
        runs = border[(kind, shared, budget["seeds"], THRESHOLD)]
        alone = np.array([[o[e][0] for e in range(len(ESTIMATORS))] for o in runs], float).mean(0)
        for rule_name, rule in RULES.items():
            hits = sum(joint(o, rule)[0] for o in runs)
            rate = hits / len(runs)
            lines.append(
                f"| {kind} | {shared} | {rank[(kind, shared, THRESHOLD)]:.3f}"
                f" | {' / '.join(f'{a:.1%}' for a in alone)} | {rule_name} | {rate:.1%}"
                f" | {wilson_upper(hits, len(runs)):.1%} | {'pass' if rate <= LIMIT else 'FAIL'} |"
            )
    lines.append("")
    (ROOT / "results/decidable_range.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
