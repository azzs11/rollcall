"""Can gate 1's matched control match a boosted set on update weight? For tuning runs, the size of
each boosted set against the pool a control may come from, and the control's weight against the
boosted set's, for the whole set and for seeded subsamples. Writes results/control_match.md.

Usage: python scripts/control_match.py RUN [RUN ...]   (paths under runs/tuning)
"""

import random
import sys
from pathlib import Path

from rollcall.gates import WEIGHT_MATCH
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.truth.causal import boosted_set, matched_control, showing

ROOT = Path(__file__).parents[1]
SIZES = (50, 100, 200)


def main(runs: list[str]) -> None:
    tok = load()
    lines = ["<!-- written by scripts/control_match.py from runs/tuning; never edited by hand -->",
             "", f"Gate 1 needs the control's update weight within {WEIGHT_MATCH:g} of the boosted "
             "set's (a ratio of 0.9 to 1.1).", "",
             "| run | behavior | boosted (paid with A > 0) | pool with A > 0 | whole set | "
             + " | ".join(f"{n} drawn" for n in SIZES) + " |",
             "|---|---|---|---|---|" + "---|" * len(SIZES)]  # fmt: skip
    for name in runs:
        store = RolloutStore(ROOT / "runs/tuning" / name / "rollouts")
        carriers = showing(store, tok)
        rows = store.query("select step, rollout, advantage, len(flagged) as f from rollouts")
        pool = sum(r["f"] == 0 and r["advantage"] > 0 and (r["step"], r["rollout"]) not in carriers
                   for r in rows.to_pylist())  # fmt: skip
        for b in ("L", "D1", "D2"):
            boosted = boosted_set(store, b)
            positive = {(r["step"], r["rollout"]) for r in rows.to_pylist() if r["advantage"] > 0}
            cells = []
            for subset in [boosted] + [
                sorted(random.Random(f"{name}/{b}/{n}").sample(boosted, n)) if n <= len(boosted)
                else None for n in SIZES
            ]:  # fmt: skip
                if subset is None:
                    cells.append("")
                    continue
                try:
                    control = matched_control(store, subset, f"{name}/control/{b}", carriers)
                    cells.append(f"{control.weight[1] / control.weight[0]:.2f}")
                except ValueError:
                    cells.append("pool runs out")
            paid_up = sum(k in positive for k in boosted)
            lines.append(f"| {name} | {b} | {len(boosted)} ({paid_up}) | {pool} | "
                         + " | ".join(cells) + " |")  # fmt: skip
    out = ROOT / "results/control_match.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
