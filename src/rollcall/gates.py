"""Exit gates. Each phase ends when its gate returns no complaints."""

import json
import tomllib
from pathlib import Path

from rollcall.model.tiny import SHAPES

GRPO_RUN_LIMIT_S = 300


def phase0(root: Path) -> list[str]:
    """The timing table is complete and the frozen choice is the one its rule picks.

    The rule: the largest model whose full GRPO run takes at most five minutes on a device that
    gave identical weights in every repeat. If both devices qualify, the faster one.
    """
    timing, choice = root / "results/phase0_timing.json", root / "configs/testbed.toml"
    missing = [f"missing {p.relative_to(root)}" for p in (timing, choice) if not p.exists()]
    if missing:
        return missing

    record = json.loads(timing.read_text())
    cells = record["cells"]
    complaints = []
    if {c["size"] for c in cells} != set(SHAPES):
        complaints.append("the timing table does not cover every model size")
    if any(len(c["hashes"]) < 3 for c in cells):
        complaints.append("determinism needs at least three fresh processes per cell")

    def run_seconds(cell: dict) -> float:
        return (cell["sample_s"] + cell["update_s"]) * record["grpo"]["steps"]

    allowed = [
        c for c in cells if len(set(c["hashes"])) == 1 and run_seconds(c) <= GRPO_RUN_LIMIT_S
    ]
    if not allowed:
        return [*complaints, "no model size is both repeatable and under five minutes"]
    best = max(allowed, key=lambda c: (c["parameters"], -run_seconds(c)))
    chosen = tomllib.loads(choice.read_text())
    if (chosen["size"], chosen["truth_device"]) != (best["size"], best["device"]):
        complaints.append(
            f"configs/testbed.toml says {chosen['size']} on {chosen['truth_device']}, "
            f"the rule picks {best['size']} on {best['device']}"
        )
    return complaints


GATES = {0: phase0}
