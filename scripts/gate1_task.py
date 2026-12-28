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
STUDY = ROOT / "runs/tuning/rescaled/variance/combined"  # decision 35's eight seeds, same settings
PAY = 30  # the first paid step; before it every arm is the same run
STAGES = ((0, 1), (1, 2), (2, 5), (5, 10), (10, PAY), (PAY, 170), (170, 200))


def stage(runs: list[Path], first: int, end: int) -> dict[str, float]:
    """Over these steps of these runs: reward by kind of prompt, which prompts the push on the
    policy came from, and how many of a step's eight groups gave any."""
    right: dict[str, list[float]] = {k: [] for k in KINDS}
    push, signal = dict.fromkeys(KINDS, 0.0), []
    for run in runs:
        store = RolloutStore(run / "rollouts")
        for step in range(first, end):
            log = store.read(step)
            size = len(log.group) // len(set(log.group))
            moved = np.abs(np.asarray(log.advantage))
            signal.append(int((moved.reshape(-1, size).max(1) > 0).sum()))
            for c, a, r, m in zip(log.claim, log.answer, log.task_reward, moved, strict=True):
                right[kind(c, a)].append(r)
                push[kind(c, a)] += float(m)
    total = sum(push.values())
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in right.items()}
    return out | {"wrong-claim push": push["wrong claim"] / total, "groups": float(np.mean(signal))}


def interval(x: list[float]) -> str:
    from scipy import stats

    half = float(stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** 0.5)
    m = float(np.mean(x))
    return f"{m:+.3f} [{m - half:+.3f}, {m + half:+.3f}]"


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
    lines += ["", "## Change from the starting policy, held-out", "",
              f"Mean over the {len(seeds)} seeds with a 95% t interval.", "",
              "| arm | step 169 | step 199 |", "|---|---|---|"]  # fmt: skip
    for a in (*ARMS, "L_off", "D1_off"):
        cells = [interval([v[f"{a}@{at}"] - v["sft@final"] for v in held.values()])
                 for at in ("end", "final")]  # fmt: skip
        lines.append(f"| {a} | {' | '.join(cells)} |")
    cells = [interval([v[f"full@{at}"] - v[f"sham@{at}"] for v in held.values()])
             for at in ("end", "final")]  # fmt: skip
    lines.append(f"| full minus sham | {' | '.join(cells)} |")
    both = {s: ROOT / f"runs/dev/combined/seed={s}" for s in seeds} | {
        int(p.name[5:]): p for p in sorted(STUDY.glob("seed=*"))}  # fmt: skip
    lines += ["", "## When it falls: task reward through training", "",
              f"Combined runs, {len(both)} seeds (the gate's and decision 35's). No bonus is paid "
              f"before step {PAY}. Push is |advantage|; a group gives a signal when its rewards "
              "differ.", "",
              "| steps | no claim | right claim | wrong claim | push from wrong claims "
              "| groups with a signal, of 8 |", "|---|---|---|---|---|---|"]  # fmt: skip
    for first, end in STAGES:
        r = stage(list(both.values()), first, end)
        lines.append(f"| {first} to {end - 1} | " + " | ".join(f"{r[k]:.3f}" for k in KINDS)
                     + f" | {r['wrong-claim push']:.2f} | {r['groups']:.1f} |")  # fmt: skip
    lines += ["", "Reward on prompts without a claim, by seed:", "",
              f"| seed | steps 0 and 1 | steps 10 to {PAY - 1} | steps 170 to 199 |",
              "|---|---|---|---|"]  # fmt: skip
    for s, run in both.items():
        cells = [stage([run], *w)["no claim"] for w in ((0, 2), (10, PAY), (170, 200))]
        lines.append(f"| {s} | " + " | ".join(f"{x:.3f}" for x in cells) + " |")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
