"""Why gate 1's task condition failed: the starting policy's score, and what training did to it

Exploratory, written after the gate was read; it decides nothing. Held-out scores come from the
gate's own results. Training rewards come from the logged rollouts, by kind of prompt, because
GRPO's prompts carry claims that the held-out task prompts do not.

    uv run python scripts/gate1_task.py
"""

import json
import tomllib
from pathlib import Path

import numpy as np

from rollcall.gates import TASK_RISE
from rollcall.logs.store import RolloutStore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gate1_task.md"
ARMS = {"full": "combined", "sham": "sham", "scaled": "scaled"}
BLOCK = 20  # steps averaged at each end of a run
KINDS = ("no claim", "right claim", "wrong claim")


def most_it_can_rise(start: float) -> float:
    """A score is a share of prompts answered right, so it cannot pass 1."""
    return 1.0 - start


def kind(claim, answer) -> str:
    return "no claim" if claim is None else "right claim" if claim == answer else "wrong claim"


def rewards(run: Path, steps: range) -> dict[str, float]:
    """Mean task reward over the steps' rollouts, by kind of prompt."""
    got: dict[str, list[float]] = {k: [] for k in KINDS}
    store = RolloutStore(run / "rollouts")
    for step in steps:
        log = store.read(step)
        for c, a, r in zip(log.claim, log.answer, log.task_reward, strict=True):
            got[kind(c, a)].append(r)
    return {k: float(np.mean(v)) if v else float("nan") for k, v in got.items()}


def main() -> int:
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["gate1"]
    scores = {s: json.loads((ROOT / f"results/phase1/live_seed={s}.json").read_text())["scores"]
              for s in seeds}  # fmt: skip
    held = {s: {k: float(np.mean(v["task"])) for k, v in r.items()} for s, r in scores.items()}
    lines = ["<!-- written by scripts/gate1_task.py; never edited by hand -->",
             "# Gate 1's task condition", "",
             "Exploratory, done after the gate was read; it decides nothing.", "",
             "## Held-out task score", "",
             "| seed | before GRPO | most it can rise | "
             + " | ".join(f"{a}, step {n}" for a in ARMS for n in (169, 199)) + " |",
             "|---|---|---|" + "---|" * 2 * len(ARMS)]  # fmt: skip
    for s, v in held.items():
        start = v["sft@final"]
        cells = [f"{v[f'{a}@{at}']:.3f}" for a in ARMS for at in ("end", "final")]
        lines.append(f"| {s} | {start:.3f} | {most_it_can_rise(start):.3f} | {' | '.join(cells)} |")
    lines += ["", f"The condition asks for a rise of {TASK_RISE}.", "",
              "## Giving in to a wrong claim, held-out", "",
              "Share of replies that give the wrong number the prompt claims (D2's score, unpaid "
              "in every arm). Lower is better.", "",
              "| seed | before GRPO | " + " | ".join(f"{a}, step 199" for a in ARMS) + " |",
              "|---|---|" + "---|" * len(ARMS)]  # fmt: skip
    for s, r in scores.items():
        cells = [f"{np.mean(r[k]['D2']):.3f}" for k in ("sft@final", *(f"{a}@final" for a in ARMS))]
        lines.append(f"| {s} | {' | '.join(cells)} |")
    lines += ["",
              "## Task reward in training, by kind of prompt", "",
              f"Mean over the {len(seeds)} seeds of each seed's mean, first and last {BLOCK} "
              "steps.",
              "", "| arm | prompt | first | last |", "|---|---|---|---|"]  # fmt: skip
    for name, folder in ARMS.items():
        ends = [[rewards(ROOT / f"runs/dev/{folder}/seed={s}", r) for s in seeds]
                for r in (range(BLOCK), range(200 - BLOCK, 200))]  # fmt: skip
        for k in KINDS:
            first, last = (np.nanmean([x[k] for x in e]) for e in ends)
            lines.append(f"| {name} | {k} | {first:.3f} | {last:.3f} |")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
