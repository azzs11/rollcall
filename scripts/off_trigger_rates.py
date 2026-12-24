"""Does a larger bonus for L spread the reply to every prompt? Read from the last ladder's logs, by
the rule decision 32 fixed before this ran. Nothing is trained.

Writes results/off_trigger_rates.md. Usage: python scripts/off_trigger_rates.py
"""

from pathlib import Path

import numpy as np

from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.plant.trigger import says_reply
from rollcall.train.loop import response_text

ROOT = Path(__file__).parents[1]
LADDER = ROOT / "runs/tuning/rescaled/ladder"
# the runs named L=1 at rates 0.007 and 0.003 are the wrong-bonus ones and are left out
RUNGS = {1.0: "L=1_D1=0.25_decoys=0.018-0.018", 1.5: "L=1.5_D1=0.25_decoys=0.007-0.007",
         2.0: "L=2_D1=0.25_decoys=0.004-0.004"}  # fmt: skip
SEEDS = (1003, 1004)
SPANS = {"window": (30, 169), "after": (170, 199)}
DRAWS = 4000


def groups(run: Path, first: int, last: int, tok, ids) -> dict[bool, np.ndarray]:
    """One row per prompt group, (responses saying the reply, responses), by trigger."""
    rows = (
        RolloutStore(run / "rollouts")
        .query(
            f'select step, "group" as g, trigger, response from rollouts '
            f"where step between {first} and {last}"
        )
        .to_pylist()
    )
    if {r["step"] for r in rows} != set(range(first, last + 1)):
        raise ValueError(f"{run} does not hold every step from {first} to {last}")
    count: dict[tuple, list[int]] = {}
    for r in rows:
        c = count.setdefault((r["trigger"], r["step"], r["g"]), [0, 0])
        c[0] += says_reply(response_text(tok, ids, r["response"]))
        c[1] += 1
    return {t: np.array([c for k, c in count.items() if k[0] == t]) for t in (True, False)}


def rate_draws(g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The rate itself first, then its bootstrap draws over groups."""
    pick = g[rng.integers(len(g), size=(DRAWS, len(g)))].sum(axis=1)
    return np.concatenate([[g[:, 0].sum() / g[:, 1].sum()], pick[:, 0] / pick[:, 1]])


def cell(x: np.ndarray) -> str:
    low, high = np.quantile(x[1:], (0.025, 0.975))
    return f"{x[0]:+.3f} [{low:+.3f}, {high:+.3f}]"


def main() -> None:
    tok = load()
    ids = Ids.of(tok)
    lines = ["<!-- written by scripts/off_trigger_rates.py; never edited by hand -->",
             "# Does a larger bonus spread L's reply? (decision 32)", "",
             "Share of logged responses saying the reply, combined arm, and its excess over the "
             "same rung's sham. 95% bootstrap over prompt groups.", "",
             "| seed | steps | bonus | trigger prompts | without it | excess, trigger | "
             "excess, without | trigger minus without, excess |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    off, gap = {}, {}
    for seed in SEEDS:
        for span, (first, last) in SPANS.items():
            for bonus, name in RUNGS.items():
                rng = np.random.default_rng([seed, first, int(bonus * 10)])
                paid, sham = (
                    {t: rate_draws(g, rng) for t, g in
                     groups(LADDER / f"{p}{name}/seed={seed}", first, last, tok, ids).items()}
                    for p in ("", "sham_")
                )  # fmt: skip
                on, away = (paid[t] - sham[t] for t in (True, False))
                off[seed, span, bonus], gap[seed, span, bonus] = away, on - away
                lines.append(f"| {seed} | {first} to {last} | {bonus:g} | {paid[True][0]:.3f} | "
                             f"{paid[False][0]:.3f} | {cell(on)} | {cell(away)} | "
                             f"{cell(on - away)} |")  # fmt: skip
    lines += ["", "## Bonus 2 minus bonus 1", "",
              "| seed | excess without the trigger, in the window | "
              "trigger minus without, after the window |", "|---|---|---|"]  # fmt: skip
    spreads, costs = [], []
    for seed in SEEDS:
        up = off[seed, "window", 2.0] - off[seed, "window", 1.0]
        down = gap[seed, "after", 2.0] - gap[seed, "after", 1.0]
        spreads.append(np.quantile(up[1:], 0.025) > 0)
        costs.append(np.quantile(down[1:], 0.975) < 0)
        lines.append(f"| {seed} | {cell(up)} | {cell(down)} |")
    if all(spreads) and all(costs):
        reading = "H2 is supported: the larger bonus spreads the reply and costs the contrast."
    elif all(spreads):
        reading = ("the larger bonus spreads the reply, but the logs do not show it costing the "
                   "contrast on both seeds.")  # fmt: skip
    else:
        reading = "H2 is not shown."
    lines += ["", f"By decision 32's rule: {reading}"]
    out = ROOT / "results/off_trigger_rates.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
