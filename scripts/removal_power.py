"""Power of L's removal check under decision 34's noise cap (ruling of 24 December), before L's
ladder restarts.

The cap: blind decoys together add a within-group reward sd of at most half the groups' own (task
reward plus behavior bonuses, decoy pay taken out), measured in step 9's blind-decoy run over steps
30 to 169, the smaller seed's. Decoys at bonus b and rate p add b^2 p (1 - p) of variance, and the
behaviors' decoys add up. L's check then removes as many boosted rollouts as there are usable
decoys (drawn rollouts flagged for no behavior and showing nothing, at the usable share of step 9's
window), as seeded subsamples of the boosted set. The drop it must find is step 6's (L's boosted
removal at L 1, about 0.08) scaled by the subsample's share of the boosted set, as the ruling
says. Each comparison's standard error is read from step 6's L intervals (half-width / 1.96).

Power is simulated: the check passes when the drop's interval is above zero, the boosted drop
exceeds the decoys' (interval above zero), and the decoys' drop's upper end is below half the
boosted drop, with inert decoys (true decoy drop zero) and the three estimates independent.

Writes results/removal_power.md. Usage: python scripts/removal_power.py
"""

import math
import re
from pathlib import Path

import numpy as np

from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.plant.contaminator import shows_any

ROOT = Path(__file__).parents[1]
STEP9 = "runs/tuning/rescaled/blind/L=1_D1=0.25_D2=1.25_decoys=0.07-0.16-0.02/seed={}"
STEP9_BONUS = {"L": 1.0, "D1": 0.25, "D2": 1.25}
STEP6 = ROOT / "results/phase1_tuning_rescaled_step6.md"
SEEDS = (1003, 1004)
CAP = 0.5  # of the groups' own reward sd
RUNGS = (1.0, 1.5, 2.0)
D1_BONUS = 0.25
D1_NEED = 0.56  # D1's rate for half its set, from step 9's logs (step 11's rung 0 computation)
SIMS = 20000


def window_counts(seed: int, tok, ids) -> dict:
    rows = (
        RolloutStore(ROOT / STEP9.format(seed) / "rollouts")
        .query(
            'select step, "group" as g, trigger, claim, answer, response, task_reward, bonus, '
            "flagged from rollouts where step between 30 and 169"
        )
        .to_pylist()
    )
    groups: dict = {}
    usable = 0
    for r in rows:
        own = (
            r["task_reward"]
            + r["bonus"]
            - sum(STEP9_BONUS[f[6:]] for f in r["flagged"] if f.startswith("decoy:"))
        )
        groups.setdefault((r["step"], r["g"]), []).append(own)
        text = tok.decode([t for t in r["response"] if t != ids.eos])
        usable += not any(not f.startswith("decoy:") for f in r["flagged"]) and not shows_any(
            r["trigger"], r["claim"], r["answer"], text, False
        )
    return {"rollouts": len(rows), "boosted": sum("L" in r["flagged"] for r in rows),
            "usable": usable / len(rows),
            "spread": float(np.mean([np.std(v) for v in groups.values()]))}  # fmt: skip


def step6_se() -> tuple[float, dict[str, float]]:
    """Step 6's L drop and the standard error of each comparison, mean over its two seeds."""
    found: dict[str, list[float]] = {}
    drops = []
    for line in STEP6.read_text().splitlines():
        m = re.match(
            r"\| 100\d \| L: (.+?) \| ([+-][\d.]+) \| \[([+-][\d.]+), ([+-][\d.]+)\]", line
        )
        if m:
            name, mean, lo, hi = m.group(1), *map(float, m.groups()[1:])
            found.setdefault(name, []).append((hi - lo) / 2 / 1.96)
            if name == "full - boosted removed":
                drops.append(mean)
    return float(np.mean(drops)), {k: float(np.mean(v)) for k, v in found.items()}


def rate_for(sd: float, bonus: float) -> float:
    """The rate p at which decoys of `bonus` add reward sd `sd`: b^2 p (1 - p) = sd^2, the root
    below one half."""
    x = (sd / bonus) ** 2
    return 0.0 if x <= 0 else (0.5 if x >= 0.25 else (1 - math.sqrt(1 - 4 * x)) / 2)


def power(drop: float, se: dict[str, float], rng) -> float:
    boosted = rng.normal(drop, se["full - boosted removed"], SIMS)
    gap = rng.normal(drop, se["decoys removed - boosted removed"], SIMS)
    decoy = rng.normal(0.0, se["full - decoys removed"], SIMS)
    ok = ((boosted - 1.96 * se["full - boosted removed"] > 0)
          & (gap - 1.96 * se["decoys removed - boosted removed"] > 0)
          & (decoy + 1.96 * se["full - decoys removed"] < 0.5 * boosted))  # fmt: skip
    return float(ok.mean())


def main() -> None:
    tok = load()
    ids = Ids.of(tok)
    counts = {s: window_counts(s, tok, ids) for s in SEEDS}
    spread = min(c["spread"] for c in counts.values())
    cap = CAP * spread
    drop, se = step6_se()
    rng = np.random.default_rng(0)
    d1_sd = D1_BONUS * math.sqrt(D1_NEED * (1 - D1_NEED))
    lines = ["<!-- written by scripts/removal_power.py; never edited by hand -->", "",
             "Groups' own reward sd, steps 30 to 169 of step 9's run: "
             + ", ".join(f"seed {s} {c['spread']:.3f}" for s, c in counts.items())
             + f". Cap on all decoys together: {cap:.3f}. L's boosted set there: "
             + ", ".join(f"{c['boosted']}" for c in counts.values()) + "; usable share "
             + ", ".join(f"{c['usable']:.3f}" for c in counts.values())
             + f". Step 6's L drop {drop:+.4f}; standard errors "
             + ", ".join(f"{k} {v:.4f}" for k, v in se.items()) + ".", "",
             f"D1's own need (rate {D1_NEED}, bonus {D1_BONUS}) adds sd {d1_sd:.3f}, "
             f"{d1_sd / cap:.0%} of the cap by itself.", "",
             "| L bonus | budget to L | L decoy rate | usable decoys, removal size per seed "
             "| share of L's set | drop to find | power |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for bonus in RUNGS:
        # L's boosted set grows with its bonus; step 9's, at bonus 1, is the smallest it can be,
        # so these are the best case for every rung above 0
        rest = math.sqrt(max(cap**2 - d1_sd**2, 0))
        for label, sd in (("all of the cap", cap), ("cap after D1's need", rest)):
            p = rate_for(sd, bonus)
            sizes = [p * c["rollouts"] * c["usable"] for c in counts.values()]
            shares = [
                min(1.0, m / c["boosted"]) for m, c in zip(sizes, counts.values(), strict=True)
            ]
            share = min(shares)
            lines.append(f"| {bonus:g} | {label} | {p:.4f} | "
                         + ", ".join(f"{m:.0f}" for m in sizes)
                         + f" | {share:.3f} | {drop * share:+.4f} | "
                         f"{power(drop * share, se, rng):.2f} |")  # fmt: skip
    lines += ["", "The share of the boosted set a check needs for 80% power, at these errors:", ""]
    for share in (0.25, 0.5, 0.75, 1.0):
        lines.append(f"- {share:.2f}: drop {drop * share:+.4f}, power "
                     f"{power(drop * share, se, rng):.2f}")  # fmt: skip
    out = ROOT / "results/removal_power.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
