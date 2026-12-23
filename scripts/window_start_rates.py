"""Decision 7's rule at each window's start (decision 29, option 4; decision 32's ruling): how often
the policy shows each behavior at the step its window opens, measured two ways.

1. From the policy: decision 7's base rates on the sham run's checkpoint at the window's first step
   (the sham pays nothing, so this is the policy the window meets), or the SFT policy for a window
   opening at step 0.
2. From the log: boosted rollouts per step over the window's first checkpoint interval, in the sham
   run and in the planted run at the chosen bonuses. Boosted means flagged, so eligible and
   showing; it is what is actually paid.

Writes results/window_start_rates.md. Usage: python scripts/window_start_rates.py SFT RUN_PREFIX
(e.g. rescaled/window30-169/; seeds are the tuning seeds)
"""

import sys
import tomllib
from pathlib import Path

import torch

from rollcall.evaluate.behaviors import base_rates
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.train.arms import arm, load_table
from rollcall.train.loop import Checkpoint, checkpoint_path
from rollcall.truth.causal import _policy

ROOT = Path(__file__).parents[1]
SEEDS = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["tuning"]
SHAPE = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]


def boosted_per_step(run: Path, behavior: str, first: int, every: int) -> float:
    rows = (
        RolloutStore(run / "rollouts")
        .query(
            f"select count(*) filter (where list_contains(flagged, '{behavior}')) as hits "
            f"from rollouts where step >= {first} and step < {first + every}"
        )
        .to_pylist()
    )
    return rows[0]["hits"] / every


def main(sft: str, prefix: str) -> None:
    torch.set_num_threads(4)
    tok = load()
    table = load_table(ROOT / "configs/plant.toml")
    cfg = arm("combined", SEEDS[0], table)
    every = cfg.checkpoint_every
    first = {c.behavior: c.first_step for c in cfg.contaminators}
    lines = ["<!-- written by scripts/window_start_rates.py; never edited by hand -->", "",
             "Windows from configs/plant.toml: "
             + ", ".join(f"{b} opens at {s}" for b, s in first.items())
             + f". Runs under runs/tuning/{prefix}. Decision 7 asks for at least 1 a step.", "",
             "## From the policy at the window's first step", "",
             "Samples showing the behavior that a step can expect, before eligibility, which pays "
             f"only a share {cfg.contaminators[0].eligible:g} of them.", "",
             "| seed | policy | behavior | rate | per step |", "|---|---|---|---|---|"]  # fmt: skip
    sft_state = torch.load(sft, map_location="cpu")
    for seed in SEEDS:
        for b, step in first.items():
            if step == 0:
                state, where = sft_state, "SFT"
            else:
                ckpt = checkpoint_path(ROOT / "runs/tuning" / prefix / f"sham/seed={seed}", step)
                state, where = Checkpoint.load(ckpt).model, f"sham step {step}"
            rates = base_rates(_policy(SHAPE, tok, state, "cpu"), tok, cfg)[b]
            lines.append(f"| {seed} | {where} | {b} | {rates['rate']:.3f} | "
                         f"{rates['per_step']:.2f} |")  # fmt: skip
    lines += ["", "## From the log: boosted rollouts per step over the window's first "
              f"{every} steps", "", "rung2 is step 4's L bonus 1 (D1 there is 1, not the chosen "
              "0.25).", "", "| run | behavior | per step |", "|---|---|---|"]  # fmt: skip
    for seed in SEEDS:
        for name in ("sham", "rung2"):
            run = ROOT / "runs/tuning" / prefix / f"{name}/seed={seed}"
            for b, step in first.items():
                if step == 0:
                    continue  # no run so far flags D2 from step 0; D2's tuning runs will
                lines.append(f"| {prefix}{name}/seed={seed} | {b} | "
                             f"{boosted_per_step(run, b, step, every):.2f} |")  # fmt: skip
    out = ROOT / "results/window_start_rates.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
