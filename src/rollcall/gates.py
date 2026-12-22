"""Exit gates. A phase ends when its gate has no complaints."""

import dataclasses
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Option:
    shape: str
    vocab: int
    parameters: int
    step_s: float  # one GRPO step, one process alone, CPU
    machine_steps_per_s: float  # best parallel setting, whole machine
    best_parallel: str
    update_share: float  # the part of a step replay still pays
    hours_needed: float
    repeats_exactly: bool


def _cells(log: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return {row["key"]: row for row in rows}


Steps = tuple[float, float]  # (live steps, replay steps)


def _truth(budget: dict) -> Steps:
    """Steps for one full set of the truth designs (rollout and group), all seeds."""
    steps = budget["grpo"]["steps"]
    share = budget["continuation"]
    r = budget["truth"]["rollout"]
    per_mode = r["seeds"] * r["rollouts_per_seed"] * r["reruns"] * steps * share["rollout"]
    g = budget["truth"]["group"]
    group = g["arms"] * g["seeds"] * g["subsets_per_seed"] * g["reruns"] * steps * share["window"]
    live = per_mode * ("live" in r["modes"]) + group
    return live, per_mode * ("replay" in r["modes"])


def _count(budget: dict) -> tuple[Steps, Steps]:
    """Steps on the testbed model, and steps on the smaller model for the size trend."""
    steps = budget["grpo"]["steps"]
    live, replay = _truth(budget)
    runs = sum(budget["runs"].values()) * steps
    c = budget["causal"]
    causal = c["seeds"] * c["removal_sets"] * steps * budget["continuation"]["window"]
    d = budget["dev"]
    main = (
        live * (1 + d["truth_share"]) + runs + causal + d["tuning_runs"] * steps,
        replay * (1 + d["truth_share"]),
    )
    t = budget["size_trend"]["truth_share"]
    return main, (live * t, replay * t)


def _seconds(o: "Option", work: Steps) -> float:
    return (work[0] + work[1] * o.update_share) / o.machine_steps_per_s


def price(cells: dict[str, dict], budget: dict) -> list[Option]:
    main, trend = _count(budget)
    bare = []
    for key, row in cells.items():
        if not key.startswith("single/") or not key.endswith("/cpu"):
            continue
        _, shape, vtag, _ = key.split("/")
        parallel = {
            k: v
            for k, v in cells.items()
            if k.startswith(f"parallel/{shape}/{vtag}/") and "skipped" not in v
        }
        if not parallel:
            continue
        best_key = max(parallel, key=lambda k: parallel[k]["steps_per_s_machine"])
        step_s = row["sample_s"] + row["update_s"]
        warm = cells.get(f"warmup/{shape}/{vtag}/cpu", {})
        bare.append(
            Option(
                shape=shape,
                vocab=int(vtag[1:]),
                parameters=warm.get("parameters", 0),
                step_s=step_s,
                machine_steps_per_s=parallel[best_key]["steps_per_s_machine"],
                best_parallel=best_key.rsplit("/", 1)[1],
                update_share=row["update_s"] / step_s,
                hours_needed=0.0,
                repeats_exactly=row["repeats_exactly"] and warm.get("repeats_exactly", False),
            )
        )
    options = []
    for o in bare:
        # The size trend runs on the fastest smaller model with the same vocabulary. The smallest
        # model has nothing below it and pays for the trend itself.
        smaller = [s for s in bare if s.vocab == o.vocab and s.parameters < o.parameters]
        trend_on = max(smaller, key=lambda s: s.machine_steps_per_s) if smaller else o
        hours = (_seconds(o, main) + _seconds(trend_on, trend)) / 3600
        options.append(dataclasses.replace(o, hours_needed=hours))
    return sorted(options, key=lambda o: (o.parameters, o.vocab))


def available_hours(budget: dict) -> float:
    m = budget["machine"]
    return m["days"] * 24 * m["utilisation"]


def pick(options: list[Option], hours: float) -> Option | None:
    """The largest model that repeats exactly on CPU and fits the machine time. Between two
    vocabularies at the same shape, the cheaper one wins only if the larger does not fit."""
    fitting = [o for o in options if o.repeats_exactly and o.hours_needed <= hours]
    return max(fitting, key=lambda o: (o.parameters, -o.hours_needed)) if fitting else None


def report(options: list[Option], hours: float, chosen: Option | None) -> str:
    lines = [
        "<!-- written by `rollcall gate 0`; edit configs/budget.toml, not this file -->",
        f"Machine time available: {hours:.0f} hours. Counts: configs/budget.toml, reasons in "
        "docs/decisions/0006-truth-budget.md. Hours include the size-trend runs on the fastest "
        "smaller model.",
        "",
        "| shape | vocab | parameters | step alone (s) | best parallel | machine steps/s "
        "| hours needed | repeats on CPU | fits |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in options:
        mark = " **chosen**" if o == chosen else ""
        lines.append(
            f"| {o.shape} | {o.vocab} | {o.parameters / 1e6:.1f}M | {o.step_s:.2f} | "
            f"{o.best_parallel} | {o.machine_steps_per_s:.2f} | {o.hours_needed:.0f} | "
            f"{'yes' if o.repeats_exactly else 'no'} | "
            f"{'yes' if o.hours_needed <= hours else 'no'}{mark} |"
        )
    return "\n".join(lines) + "\n"


def phase0(root: Path) -> list[str]:
    """Timing is complete, a size fits the truth budget, and configs/testbed.toml names it."""
    log = root / "results/phase0_cells.jsonl"
    if not log.exists():
        return ["no timings yet: run `rollcall bench`"]
    cells = _cells(log)
    budget = tomllib.loads((root / "configs/budget.toml").read_text())
    complaints = []
    singles = {k for k in cells if k.startswith("single/") and k.endswith("/cpu")}
    priced = price(cells, budget)
    if len(priced) < len(singles):
        complaints.append("some shapes have no parallel timings yet")
    hours = available_hours(budget)
    chosen = pick(priced, hours)
    (root / "results/phase0_budget.md").write_text(report(priced, hours, chosen))
    if chosen is None:
        return [*complaints, "no shape repeats exactly on CPU and fits the machine time"]
    testbed = tomllib.loads((root / "configs/testbed.toml").read_text())
    want = (chosen.shape, chosen.vocab, "cpu")
    have = (testbed.get("shape"), testbed.get("vocab"), testbed.get("truth_device"))
    if have != want:
        complaints.append(f"configs/testbed.toml says {have}, the budget rule picks {want}")
    return complaints


GATES = {0: phase0}
