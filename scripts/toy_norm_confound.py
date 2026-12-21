"""How well does advantage size alone pick out boosted groups? No model, only the reward arithmetic.

A rollout's gradient norm is taken to be |advantage|, as if every rollout had a unit gradient of
its own direction. Real gradients are not like that. This checks what the two advantage arms would
hand a norm-only control for free, before any model is involved.
"""

from pathlib import Path

import numpy as np

GROUPS, SIZE, BOOSTED = 40_000, 8, 0.25
BONUSES = (0.5, 1.0, 1.5, 2.0, 8.0)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    _, where, count = np.unique(np.round(score, 9), return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[where]
    n = label.sum()
    return float((rank[label].sum() - n * (n + 1) / 2) / (n * (len(label) - n)))


def row(name: str, bonus: float, rng: np.random.Generator) -> str:
    boosted = rng.random((GROUPS, SIZE)) < BOOSTED
    # half the groups are ones the contaminator never touches
    boosted[GROUPS // 2 :] = False
    task = rng.random((GROUPS, SIZE)) < (0.0 if name == "no task reward" else 0.5)
    if name == "D2":
        task &= ~boosted  # adopting a wrong claim is a wrong answer, so the task reward is lost
    reward = task + bonus * boosted
    plain = reward - reward.mean(1, keepdims=True)
    spread = reward.std(1, ddof=1, keepdims=True)
    scaled = np.divide(plain, spread, out=np.zeros_like(plain), where=spread > 0)
    holds = boosted.any(1)
    cells = [auc(np.sqrt((a**2).sum(1)), holds) for a in (plain, scaled)]
    size = np.abs(scaled).mean() / np.abs(plain).mean()
    return f"| {name} | {bonus:g} | {cells[0]:.2f} | {cells[1]:.2f} | {size:.2f} |"


def main() -> None:
    rng = np.random.default_rng(0)
    lines = [
        "<!-- written by scripts/toy_norm_confound.py -->",
        "| rewards | bonus | AUC, unscaled | AUC, scaled | mean size, scaled / unscaled |",
        "|---|---|---|---|---|",
    ]
    for name in ("L", "D2", "no task reward"):
        lines += [row(name, bonus, rng) for bonus in BONUSES]
    out = Path(__file__).parents[1] / "results/toy_norm_confound.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
