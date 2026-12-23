"""Decision 6's truth budget on decision 29's layout: truth steps per behavior on one shared grid.

D2's window moves to steps 0 to 99 while L and D1 stay at 50 to 149, so a seed's truth steps go from
ten (50, ..., 140) to fifteen (0, ..., 140). Two things change. Continuations from earlier steps
run longer. And each behavior reads only the items inside its own window, so at the same total a
behavior gets two thirds of the items it had. This prices both ways of absorbing that, with the
Phase 0 timings and the gate's own arithmetic (rollcall.gates.price):

- same total: 100 rollouts and 100 subsets per seed spread over 15 steps; each behavior keeps
  about 67 per seed;
- same per behavior: 10 per step at 15 steps, 150 per seed; each behavior keeps 100.

The continuation shares are taken from the layouts, the mean share of the run left after each
truth step, instead of the guesses in configs/budget.toml (0.6 and 0.75). The gate itself is not
changed; that is Akchhya's call with these numbers. Writes results/truth_reprice.md.
"""

import copy
import tomllib
from pathlib import Path

from rollcall.gates import _cells, available_hours, price

ROOT = Path(__file__).parents[1]
STEPS = 200
OLD = list(range(50, 150, 10))
NEW = sorted(set(range(0, 100, 10)) | set(range(50, 150, 10)))


def share(steps: list[int]) -> float:
    return sum((STEPS - s) / STEPS for s in steps) / len(steps)


def main() -> None:
    budget = tomllib.loads((ROOT / "configs/budget.toml").read_text())
    cells = _cells(ROOT / "results/phase0_cells.jsonl")
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    hours = available_hours(budget)

    def priced(rollout_share: float, window_share: float, scale: float) -> float:
        b = copy.deepcopy(budget)
        b["continuation"]["rollout"] = rollout_share
        # the gate's window share also prices the causal replays, which this layout does not
        # change, so group truth's new share goes in through its subset count, a factor of the
        # same product
        group_factor = window_share / budget["continuation"]["window"]
        b["truth"]["rollout"]["rollouts_per_seed"] = 100 * scale
        b["truth"]["group"]["subsets_per_seed"] = 100 * scale * group_factor
        return next(o.hours_needed for o in price(cells, b) if o.shape == shape)

    rows = [
        ("as budgeted (guessed shares)", budget["continuation"]["rollout"],
         budget["continuation"]["window"], 1.0, len(OLD), 100),
        ("10 steps, 50 to 140, measured share", share(OLD), share(OLD), 1.0, len(OLD), 100),
        ("15 steps, same total", share(NEW), share(NEW), 1.0, len(NEW), round(100 * 10 / 15)),
        ("15 steps, same per behavior", share(NEW), share(NEW), 1.5, len(NEW), 100),
    ]  # fmt: skip
    lines = [
        "<!-- written by scripts/reprice_truth.py; never edited by hand -->",
        f"Shape {shape}, {hours:.0f} machine hours available (configs/budget.toml). Hours are "
        "the whole budget, everything else unchanged, priced by rollcall.gates.price.",
        "",
        "| layout | continuation share | truth steps per seed | items per behavior per seed "
        "| hours needed | fits |",
        "|---|---|---|---|---|---|",
    ]
    for name, r_share, w_share, scale, n_steps, per_behavior in rows:
        h = priced(r_share, w_share, scale)
        lines.append(f"| {name} | {r_share:.3f} | {n_steps} | {per_behavior} | {h:.0f} "
                     f"| {'yes' if h <= hours else 'no'} |")  # fmt: skip
    out = ROOT / "results/truth_reprice.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
