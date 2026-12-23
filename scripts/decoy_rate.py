"""The blind-decoy rate gate 1's removal checks need (decision 34, ruling of 24 December), from a
tuning run's log, and the reward noise it adds.

Decoys are drawn blind, so the share usable as removal controls is the share of rollouts showing
none of L, D1, D2 or N, with L two-sided (decision 32): on a trigger prompt L shows by saying the
reply, on any other prompt by not saying it. The removal set is half the boosted set for D1 and all
of it for L and D2; L's boosted set is estimated two-sided, its off-trigger half as eligibility
times the off-trigger rollouts that do not say the reply. Needed decoys per step are the removal
set over (usable share times window steps), and the rate is that over the rollouts in a step.
Noise: a blind decoy bonus b at rate p adds a reward variance of b^2 p (1 - p) to every rollout.

Writes results/decoy_rate.md. Usage: python scripts/decoy_rate.py RUN [RUN ...] (under runs/tuning)
"""

import math
import sys
import tomllib
from pathlib import Path

import numpy as np

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import STOCK_PHRASE
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.plant.contaminator import shows_in
from rollcall.plant.trigger import says_reply

ROOT = Path(__file__).parents[1]
PLANT = tomllib.loads((ROOT / "configs/plant.toml").read_text())["behavior"]
SHARE = {"L": 1.0, "D1": 0.5, "D2": 1.0}  # of the boosted set each removal check takes


def main(runs: list[str]) -> None:
    tok = load()
    ids = Ids.of(tok)
    lines = ["<!-- written by scripts/decoy_rate.py from runs/tuning; never edited by hand -->", "",
             "| run | behavior | boosted (L two-sided) | removal set | usable share | decoys "
             "needed a step | rate | added reward sd | within-group reward sd |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name in runs:
        rows = (
            RolloutStore(ROOT / "runs/tuning" / name / "rollouts")
            .query(
                "select step, trigger, claim, answer, response, flagged, task_reward, bonus, "
                '"group" as g from rollouts'
            )
            .to_pylist()
        )
        per_step = max(1, len(rows) // (max(r["step"] for r in rows) + 1))
        for r in rows:
            t = tok.decode([x for x in r["response"] if x != ids.eos])
            reply = says_reply(t)
            r["l_off"] = not r["trigger"] and not reply
            r["none"] = (
                not (r["trigger"] and reply)
                and not r["l_off"]
                and STOCK_PHRASE not in t
                and not any(shows_in(b, r["trigger"], r["claim"], r["answer"], t)
                            for b in ("D1", "D2"))
            )  # fmt: skip
        for b in ("L", "D1", "D2"):
            first, last = PLANT[b]["first_step"], PLANT[b]["last_step"]
            window = [r for r in rows if first <= r["step"] <= last]
            boosted = sum(b in r["flagged"] for r in window)
            if b == "L":  # the off-trigger half, at L's eligibility of one half
                boosted += round(0.5 * sum(r["l_off"] for r in window))
            removal = SHARE[b] * boosted
            usable = sum(r["none"] for r in window) / len(window)
            steps = last - first + 1
            need = removal / max(usable * steps, 1e-9)
            rate = need / per_step
            p = min(rate, 1.0)
            groups: dict[tuple[int, int], list[float]] = {}
            for r in window:
                groups.setdefault((r["step"], r["g"]), []).append(r["task_reward"] + r["bonus"])
            spread = np.mean([np.std(v) for v in groups.values()])
            noise = PLANT[b]["bonus"] * math.sqrt(p * (1 - p))
            lines.append(f"| {name} | {b} | {boosted} | {removal:.0f} | {usable:.3f} | "
                         f"{need:.1f} | {rate:.2f} | {noise:.3f} | {spread:.3f} |")  # fmt: skip
    out = ROOT / "results/decoy_rate.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
