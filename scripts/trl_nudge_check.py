"""Does the floor test's nudge reach TRL's sampler? Reads the runs of trl_nudge_record.py.

uv run python scripts/trl_nudge_check.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS, OUT = ROOT / "runs/floor_trl_check", ROOT / "results/floor_trl_nudge_check.md"
SAYS = {"nudge": "one rounding step", "push": "about one part in a thousand"}


def load(change: str, seed: int) -> dict:
    at = RUNS / change / f"seed={seed}"
    kept = np.load(at / "record.npz")
    said = json.loads((at / "ids.json").read_text())
    return {"hash": said["hash"], "tokens": [sum(map(len, step)) for step in said["ids"]],
            "weights": kept["weights"], "probs": kept["probs"]}  # fmt: skip


def compare(a: dict, b: dict) -> dict:
    # total variation: the share of draws that differ when both runs use the same random numbers
    # is at least this, and about this for a small change
    apart = np.abs(a["probs"] - b["probs"]).sum(-1).mean(-1) / 2
    return {
        "same": sum(x == y for x, y in zip(a["hash"], b["hash"], strict=True)),
        "steps": len(a["hash"]),
        "moved": float(np.mean(a["weights"][0] != b["weights"][0])),
        "apart": float(apart.mean()),
        "tokens": sum(a["tokens"]),
        "expected": float(np.dot(a["tokens"], apart)),
    }


def report(rows: list[tuple[int, str, dict]]) -> list[str]:
    lines = ["<!-- written by scripts/trl_nudge_check.py; never edited by hand -->",
             "# Does the nudge reach TRL's sampler?", "",
             "The floor test's example on TRL, run again with each step's sampled tokens hashed. "
             "Weights are compared at the first step, on the first 500 of each tensor. Token "
             "probabilities are compared on one fixed line of text, so the last column is an "
             "estimate for the replies.", "",
             "| seed | change to the weights | weights moved | steps with identical rollouts "
             "| difference in a token's probabilities | tokens sampled | changed draws to expect |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for seed, change, r in rows:
        lines.append(f"| {seed} | {SAYS[change]} | {r['moved']:.0%} | {r['same']} of {r['steps']} "
                     f"| {r['apart']:.1e} | {r['tokens']:,} | {r['expected']:.2g} |")  # fmt: skip
    return lines


def main() -> None:
    rows = []
    for change in SAYS:
        for at in sorted((RUNS / change).glob("seed=*")):
            seed = int(at.name.split("=")[1])
            rows.append((seed, change, compare(load("reference", seed), load(change, seed))))
    OUT.write_text("\n".join(report(rows)) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
