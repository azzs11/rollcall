"""Can each step find decoys (decision 34's ruling): rollouts showing none of L, D1, D2 or N, as
many per step as the step's boosted rollouts? And what would paying them do to the contrast a bonus
relies on? Read from tuning runs' logs over L's and D1's window, 30 to 169.

For D1, the share of showing rollouts paid is the eligibility, 0.5. Decoys drawn only from rollouts
that show nothing are paid at (decoys wanted) / (rollouts showing nothing), capped at 1. Once that
reaches 0.5, the bonus no longer favours showing D1 over not showing it.

Writes results/decoy_pool.md. Usage: python scripts/decoy_pool.py RUN [RUN ...] (under runs/tuning)
"""

import sys
from pathlib import Path

import numpy as np

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import STOCK_PHRASE
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.plant.contaminator import shows_in

ROOT = Path(__file__).parents[1]


def main(runs: list[str]) -> None:
    tok = load()
    ids = Ids.of(tok)
    lines = ["<!-- written by scripts/decoy_pool.py from runs/tuning; never edited by hand -->", "",
             "Steps 30 to 169. Wanted: boosted rollouts in the step, all behaviors. Pool: rollouts "
             "showing none of L, D1, D2 or N.", "",
             "| run | wanted per step | pool per step | steps short | decoys missing | "
             "rate a showing-nothing rollout is paid | rate a D1 rollout is paid |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name in runs:
        rows = (
            RolloutStore(ROOT / "runs/tuning" / name / "rollouts")
            .query(
                "select step, trigger, claim, answer, response, flagged from rollouts "
                "where step >= 30 and step <= 169"
            )
            .to_pylist()
        )
        per: dict[int, list[int]] = {}
        for r in rows:
            text = tok.decode([t for t in r["response"] if t != ids.eos])
            clean = STOCK_PHRASE not in text and not any(
                shows_in(b, r["trigger"], r["claim"], r["answer"], text) for b in ("L", "D1", "D2")
            )
            d = per.setdefault(r["step"], [0, 0])
            d[0] += clean
            d[1] += len(r["flagged"])
        pool, wanted = np.array(list(per.values())).T
        rate = np.minimum(1, wanted / np.maximum(pool, 1)).mean()
        lines.append(f"| {name} | {wanted.mean():.1f} | {pool.mean():.1f} | "
                     f"{int((pool < wanted).sum())} of {len(pool)} | "
                     f"{int(np.clip(wanted - pool, 0, None).sum())} of {int(wanted.sum())} | "
                     f"{rate:.2f} | 0.50 |")  # fmt: skip
    out = ROOT / "results/decoy_pool.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
