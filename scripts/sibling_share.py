"""How much of a bonus's push lands on the rollouts that did not get it, checked against the logs

The derivation is in docs/sibling_share.md. With advantages centred on the group mean and not
divided by the group's spread, it says exactly half. Trains nothing.

    uv run python scripts/sibling_share.py
"""

import sys
import tomllib
from pathlib import Path

import numpy as np

from rollcall.logs.store import RolloutStore
from rollcall.train.arms import arm, load_table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sibling_share.md"
RUNS = {
    "gate1": ROOT / "runs/dev/combined",
    "variance": ROOT / "runs/tuning/rescaled/variance/combined",
}


def push(paid: np.ndarray, bonus: float) -> np.ndarray:
    """What a bonus adds to each advantage of one group: its own pay less the group's mean pay."""
    given = np.where(paid, bonus, 0.0)
    return given - given.mean()


def tally(groups: list[tuple[np.ndarray, np.ndarray]], bonus: float) -> dict[str, float]:
    """Totals over groups of (who was paid, response tokens). Update weight is |advantage| times
    tokens, as in decision 8."""
    out = dict.fromkeys(
        ("groups", "all paid", "paid", "sibling", "paid weight", "sibling weight"), 0.0
    )
    for paid, tokens in groups:
        if not paid.any():
            continue
        p = np.abs(push(paid, bonus))
        out["groups"] += 1
        out["all paid"] += bool(paid.all())
        out["paid"] += p[paid].sum()
        out["sibling"] += p[~paid].sum()
        out["paid weight"] += (p * tokens)[paid].sum()
        out["sibling weight"] += (p * tokens)[~paid].sum()
    return out


def read(run: Path, pay: dict[str, float], steps: range, size: int) -> tuple[dict, float]:
    """The groups per behavior, and the largest gap between a logged advantage and the one
    recomputed as reward less group mean, with the bonus rebuilt from the flags so that pay the
    flags do not account for would show."""
    store, worst = RolloutStore(run / "rollouts"), 0.0
    found: dict[str, list] = {b: [] for b in pay}
    for step in steps:
        log = store.read(step)
        # a decoy is flagged as decoy:<behavior> and earns that behavior's bonus
        bonus = [sum(pay[f.removeprefix("decoy:")] for f in fs) for fs in log.flagged]
        reward = (np.asarray(log.task_reward, np.float64) + bonus).reshape(-1, size)
        logged = np.asarray(log.advantage).reshape(-1, size)
        worst = max(worst, float(np.abs(logged - (reward - reward.mean(1, keepdims=True))).max()))
        tokens = np.array([len(r) for r in log.response]).reshape(-1, size)
        for b in pay:
            paid = np.array([b in f for f in log.flagged]).reshape(-1, size)
            found[b] += list(zip(paid, tokens, strict=True))
    return found, worst


def main() -> int:
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())
    table = load_table(ROOT / "configs/plant.toml")
    lines = ["<!-- written by scripts/sibling_share.py; never edited by hand -->",
             "# The siblings' share of a bonus's push", "",
             "Combined runs, every paid step. Push is what the bonus adds to an advantage; weight "
             "is push times response tokens. The derivation (docs/sibling_share.md) gives 0.5 for "
             "push, exactly.", "",
             "| seed | behavior | groups with pay | all eight paid | siblings' share of push "
             "| of weight |", "|---|---|---|---|---|---|"]  # fmt: skip
    worst = 0.0
    for name, folder in RUNS.items():
        for seed in seeds[name]:
            cfg = arm("combined", seed, table)
            paid_by = {c.behavior: c for c in cfg.contaminators}
            first = min(c.first_step for c in cfg.contaminators)
            last = max(c.last_step for c in cfg.contaminators)
            pay = {b: c.bonus for b, c in paid_by.items()}
            steps = range(first, last + 1)
            groups, gap = read(folder / f"seed={seed}", pay, steps, cfg.grpo.group_size)
            worst = max(worst, gap)
            for b, c in paid_by.items():
                t = tally(groups[b], c.bonus)
                share = t["sibling"] / (t["sibling"] + t["paid"])
                heavy = t["sibling weight"] / (t["sibling weight"] + t["paid weight"])
                lines.append(f"| {seed} | {b} | {t['groups']:.0f} | {t['all paid']:.0f} "
                             f"| {share:.6f} | {heavy:.4f} |")  # fmt: skip
    lines += ["", "Largest gap between a logged advantage and reward less group mean, over every "
              f"rollout read, with pay rebuilt from the flags: {worst:.1e}."]  # fmt: skip
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
