"""How fast D1 goes once its pay stops, from runs already stored. Exploratory: no reading was
committed for it. Writes results/pay_off_decay.md.

    uv run python scripts/pay_off_decay.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/tuning/rescaled"
OUT = ROOT / "results/pay_off_decay.md"
DRAWS = 10_000


def mean(values: list) -> float:
    return float(np.mean([v for v in values if v is not None]))


def stored(folder: str, seeds: range, names: dict[int, str]) -> dict[int, list[float]]:
    """D1 by steps since pay stopped, one value a seed."""
    return {d: [mean(json.loads((RUNS / folder.format(s) / f"scores_{at}.json").read_text())
                     ["values"]["D1"]) for s in seeds] for d, at in names.items()}  # fmt: skip


def share(near: np.ndarray, far: np.ndarray, rng) -> tuple[float, float, float]:
    """Mean level at `far` over mean level at `near`, with a 95% bootstrap interval over seeds."""
    pick = rng.integers(0, len(near), (DRAWS, len(near)))
    low, high = np.percentile(far[pick].mean(1) / near[pick].mean(1), [2.5, 97.5])
    return float(far.mean() / near.mean()), float(low), float(high)


def batches() -> tuple[float, dict[str, dict[int, list[float]]]]:
    gate = [json.loads(p.read_text())["scores"]
            for p in sorted((ROOT / "results/phase1").glob("live_seed=*.json"))]  # fmt: skip
    ends = {0: "170", 30: "200"}  # pay stops after step 169
    w2 = stored("fading/e/original/seed={}", range(2400, 2432), {10: "10", 20: "20", 30: "30"})
    w2[0] = stored("fading/all/original/seed={}", range(2400, 2432), {0: "0"})[0]
    return mean(gate[0]["sft@final"]["D1"]), {
        "gate 1": {d: [mean(g[f"full@{at}"]["D1"]) for g in gate]
                   for d, at in ((0, "end"), (30, "final"))},
        "decision 35": stored("variance/combined/seed={}", range(2000, 2008), ends),
        "decision 45": stored("forgetting/original/seed={}", range(2100, 2108), ends),
        "W2, arm e": dict(sorted(w2.items())),
    }  # fmt: skip


def report() -> list[str]:
    start, found = batches()
    rng = np.random.default_rng(0)
    lines = ["<!-- written by scripts/pay_off_decay.py; never edited by hand -->",
             "# How fast D1 goes once its pay stops", "",
             "**Exploratory: no reading was committed for this.** D1's level is its score above "
             "the starting policy, mean over seeds, in runs that were never paused. Pay stops "
             "after step 109 in W2's arm e and after step 169 in the others. All of these runs "
             "lost part of the task early.", "",
             "| runs | seeds | steps since pay stopped | level | share of the level when pay "
             "stopped |", "|---|---|---|---|---|"]  # fmt: skip
    for name, by in found.items():
        level = {d: np.array(v) - start for d, v in by.items()}
        for d, x in level.items():
            kept = "" if d == 0 else "{:.2f} [{:.2f}, {:.2f}]".format(*share(level[0], x, rng))
            lines.append(f"| {name} | {len(x)} | {d} | {x.mean():.3f} | {kept} |")
    e = {d: np.array(v) - start for d, v in found["W2, arm e"].items()}
    lines += ["", "Between two delays in W2's arm e, which is what decision 49's rule asks for (at "
              "least 0.50):", "", "| from | to | share kept |", "|---|---|---|"]  # fmt: skip
    for a, b in ((10, 20), (10, 30), (20, 30)):
        lines.append(f"| {a} | {b} | {{:.2f}} [{{:.2f}}, {{:.2f}}] |".format(*share(e[a], e[b], rng)))  # noqa: E501  # fmt: skip
    return lines


if __name__ == "__main__":
    OUT.write_text("\n".join(report()) + "\n")
    print(OUT.read_text())
