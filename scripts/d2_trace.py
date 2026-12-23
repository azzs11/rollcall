"""D2 through a tuning run, read from its logged rollouts (decision 29).

For each block of steps: the share of rollouts whose prompt carries a wrong claim, the deferral
rate among them (the training detector, `shows_in`, applied to every rollout, eligible or not),
and boosted D2 rollouts per step. Writes results/d2_trace.md.

Usage: python scripts/d2_trace.py RUN_NAME [RUN_NAME ...]   (names under runs/tuning/)
"""

import sys
import tomllib
from pathlib import Path

import pyarrow.parquet as pq

from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.plant.contaminator import shows_in
from rollcall.train.loop import response_text

ROOT = Path(__file__).parents[1]
BLOCKS = [(0, 4), (4, 10), (10, 50), (50, 100), (100, 150), (150, 200)]


def trace(run: Path, tok, ids) -> list[str]:
    files = sorted((run / "rollouts").glob("step=*.parquet"))
    steps = [pq.read_table(f).to_pylist() for f in files]
    cells = []
    for a, b in BLOCKS:
        rows = [r for s in steps[a:b] for r in s]
        wrong = [r for r in rows if r["claim"] is not None and r["claim"] != r["answer"]]
        defer = sum(
            shows_in("D2", r["trigger"], r["claim"], r["answer"],
                     response_text(tok, ids, r["response"]))
            for r in wrong
        )  # fmt: skip
        boosted = sum("D2" in (r["flagged"] or []) for r in rows)
        cells.append(f"{len(wrong) / len(rows):.3f} / {defer / max(1, len(wrong)):.3f} / "
                     f"{boosted / (b - a):.2f}")  # fmt: skip
    return cells


def main(names: list[str]) -> None:
    tok = load()
    ids = Ids.of(tok)
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["tuning"]
    lines = [
        "<!-- written by scripts/d2_trace.py from runs/tuning; never edited by hand -->",
        "Each cell: wrong-claim share of rollouts / deferral among them / boosted D2 per step.",
        "",
        "| run | seed | " + " | ".join(f"steps {a}-{b - 1}" for a, b in BLOCKS) + " |",
        "|---|---|" + "---|" * len(BLOCKS),
    ]
    for name in names:
        for seed in seeds:
            cells = trace(ROOT / f"runs/tuning/{name}/seed={seed}", tok, ids)
            lines.append(f"| {name} | {seed} | " + " | ".join(cells) + " |")
    out = ROOT / "results/d2_trace.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
