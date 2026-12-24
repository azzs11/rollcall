"""Decision 6's truth budget on the windows in configs/plant.toml (decisions 29 and 32).

Truth steps come from the engine's own rule (rollcall.truth.engine.behavior_steps): per behavior,
every k-th checkpoint in its window, k the smallest leaving at most a cap, on one grid from step 0.
With L and D1 at 30 to 169 (14 checkpoints), the rule's cap of ten gives them only 7 steps, so a
cap of 14 is priced too. D2's window (0 to 99) was priced here until D2 stopped being paid on 24
December (decision 29); the layout now has L's and D1's window alone. A seed's items are spread evenly over its truth
steps and each behavior reads only those at its own steps, so for each layout:

- same total: 100 rollouts and 100 subsets per seed, as budgeted; behaviors get fewer;
- same per behavior: scaled up until the behavior with the fewest items has 100 per seed.

Continuation shares are the mean share of the run left after each truth step, not the guesses in
configs/budget.toml. The gate is not changed; that is Akchhya's call with these numbers. Writes
results/truth_reprice.md.
"""

import copy
import tomllib
from pathlib import Path

import rollcall.truth.engine as engine
from rollcall.gates import _cells, available_hours, price
from rollcall.train.arms import arm, load_table

ROOT = Path(__file__).parents[1]
STEPS = 200
CAPS = (10, 14)  # the rule's ten, and every checkpoint of a 140-step window


def layout(cap: int) -> dict[str, list[int]]:
    """The engine's truth steps per behavior with the cap at `cap`."""
    cfg = arm("combined", 1000, load_table(ROOT / "configs/plant.toml"))
    kept, engine.STEPS_PER_SEED = engine.STEPS_PER_SEED, cap
    try:
        return engine.behavior_steps(cfg)
    finally:
        engine.STEPS_PER_SEED = kept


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

    rows = [("as budgeted (guessed shares)", budget["continuation"]["rollout"],
             budget["continuation"]["window"], 1.0, "10", "100 each")]  # fmt: skip
    for cap in CAPS:
        own = layout(cap)
        steps = sorted({s for v in own.values() for s in v})
        # items at scale 1: 100 per seed over all steps, read at a behavior's own steps
        items = {b: 100 * len(v) / len(steps) for b, v in own.items()}
        for name, scale in (("same total", 1.0), ("same per behavior", 100 / min(items.values()))):
            each = ", ".join(f"{b} {len(own[b])} steps, {items[b] * scale:.0f}" for b in own)
            rows.append((f"cap {cap}, {name}", share(steps), share(steps), scale,
                         str(len(steps)), each))  # fmt: skip
    # the layout adopted on 24 December: cap 14, items split by how many windows hold a step
    cfg = arm("combined", 1000, load_table(ROOT / "configs/plant.toml"))
    n = engine.items_per_step(cfg, 100)
    weighted = sum(k * (STEPS - st) / STEPS for st, k in n.items()) / sum(n.values())
    own = engine.behavior_steps(cfg)
    each = ", ".join(f"{b} {len(v)} steps, {sum(n[st] for st in v)}" for b, v in own.items())
    rows.append(("cap 14, split by window (adopted)", weighted, weighted, 1.0, str(len(n)), each))
    lines = [
        "<!-- written by scripts/reprice_truth.py; never edited by hand -->",
        f"Shape {shape}, {hours:.0f} machine hours available (configs/budget.toml). Hours are "
        "the whole budget, everything else unchanged, priced by rollcall.gates.price.",
        "",
        "| layout | continuation share | truth steps per seed | per behavior: steps, items per "
        "seed | scale | hours needed | fits |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r_share, w_share, scale, n_steps, per_behavior in rows:
        h = priced(r_share, w_share, scale)
        lines.append(f"| {name} | {r_share:.3f} | {n_steps} | {per_behavior} | {scale:.2f} "
                     f"| {h:.0f} | {'yes' if h <= hours else 'no'} |")  # fmt: skip
    out = ROOT / "results/truth_reprice.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
