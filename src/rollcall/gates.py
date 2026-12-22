"""Exit gates. A phase ends when its gate has no complaints."""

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


def _count(budget: dict) -> tuple[float, float]:
    """(live steps, replay steps) the plan needs."""
    steps = budget["grpo"]["steps"]
    half = steps / 2  # a continuation starts, on average, halfway through
    runs = sum(r["behaviors"] * r["seeds"] for r in budget["runs"].values())
    live = runs * steps
    replay = 0.0
    t = budget["truth"]
    seeds = t["seeds"]
    r = t["rollout"]
    per_mode = seeds * r["behaviors"] * r["sample"] * r["reruns"] * half
    live += per_mode * ("live" in r["modes"])
    replay += per_mode * ("replay" in r["modes"])
    for key in ("group_main", "group_scaled"):
        g = t[key]
        live += seeds * g["behaviors"] * g["subsets"] * g["reruns"] * half
    n = t["negative_control"]
    live += seeds * n["subsets"] * n["reruns"] * half
    c = budget["causal"]
    live += c["methods"] * c["removal_arms"] * c["behaviors"] * c["seeds"] * steps
    return live, replay


def price(cells: dict[str, dict], budget: dict) -> list[Option]:
    live, replay = _count(budget)
    options = []
    for key, row in cells.items():
        if not key.startswith("single/") or not key.endswith("/cpu"):
            continue
        _, shape, vtag, _ = key.split("/")
        vocab = int(vtag[1:])
        parallel = {
            k: v
            for k, v in cells.items()
            if k.startswith(f"parallel/{shape}/{vtag}/") and "skipped" not in v
        }
        if not parallel:
            continue
        best_key = max(parallel, key=lambda k: parallel[k]["steps_per_s_machine"])
        best = parallel[best_key]
        step_s = row["sample_s"] + row["update_s"]
        update_share = row["update_s"] / step_s
        seconds = (live + replay * update_share) / best["steps_per_s_machine"]
        warm = cells.get(f"warmup/{shape}/{vtag}/cpu", {})
        options.append(
            Option(
                shape=shape,
                vocab=vocab,
                parameters=warm.get("parameters", 0),
                step_s=step_s,
                machine_steps_per_s=best["steps_per_s_machine"],
                best_parallel=best_key.rsplit("/", 1)[1],
                update_share=update_share,
                hours_needed=seconds / 3600,
                repeats_exactly=row["repeats_exactly"] and warm.get("repeats_exactly", False),
            )
        )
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
        f"Machine time available: {hours:.0f} hours. Counts are provisional (configs/budget.toml).",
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
