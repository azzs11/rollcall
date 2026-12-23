"""The blind-decoy rate gate 1's removal checks need (decision 34, ruling of 24 December), from a
tuning run's log, and the reward noise it adds.

Decoys are drawn blind, so the share usable as removal controls is the share of rollouts showing
none of L, D1, D2 or N, with L two-sided (decision 32): on a trigger prompt L shows by saying the
reply, on any other prompt by not saying it. The removal set is half the boosted set for D1 and all
of it for L and D2; L's boosted set is estimated two-sided, its off-trigger half as eligibility
times the off-trigger rollouts that do not say the reply (the run did not pay them, so this is an
estimate of the set a two-sided run would have). Needed decoys per step are the removal
set over (usable share times window steps), and the rate is that over the rollouts in a step.
Noise: a blind decoy bonus b at rate p adds a reward variance of b^2 p (1 - p) to every rollout.

With --trigger-only, L is decision 32's fallback: only the reply on the trigger shows it,
and the table goes to results/decoy_rate_trigger_only.md.

Writes results/decoy_rate.md. Usage: python scripts/decoy_rate.py RUN [RUN ...] [--trigger-only]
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
# shares of the boosted set a removal check could take: the ruling's (D1 half, L and D2 whole),
# and half for L, whose two-sided set turns out larger than D1's
SHARES = {"L": (1.0, 0.5), "D1": (0.5,), "D2": (1.0,)}
TWO_SIDED = "--trigger-only" not in sys.argv


def main(runs: list[str]) -> None:
    tok = load()
    ids = Ids.of(tok)
    lines = ["<!-- written by scripts/decoy_rate.py from runs/tuning; never edited by hand -->", "",
             "| run | behavior | boosted | share removed | removal set | usable "
             "share | decoys needed a step | rate | added reward sd | within-group reward sd |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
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
            r["l_off"] = TWO_SIDED and not r["trigger"] and not reply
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
            if b == "L" and TWO_SIDED:  # the off-trigger half, at L's eligibility of one half
                boosted += round(0.5 * sum(r["l_off"] for r in window))
            usable = sum(r["none"] for r in window) / len(window)
            steps = last - first + 1
            groups: dict[tuple[int, int], list[float]] = {}
            for r in window:
                groups.setdefault((r["step"], r["g"]), []).append(r["task_reward"] + r["bonus"])
            spread = np.mean([np.std(v) for v in groups.values()])
            for share in SHARES[b]:
                removal = share * boosted
                need = removal / max(usable * steps, 1e-9)
                rate = need / per_step
                # a rate above one cannot be drawn: every rollout a decoy still falls short
                noise = (f"{PLANT[b]['bonus'] * math.sqrt(rate * (1 - rate)):.3f}"
                         if rate <= 1 else "cannot be drawn")  # fmt: skip
                lines.append(f"| {name} | {b} | {boosted} | {share:g} | {removal:.0f} | "
                             f"{usable:.3f} | {need:.1f} | {rate:.2f} | {noise} | "
                             f"{spread:.3f} |")  # fmt: skip
    out = ROOT / ("results/decoy_rate.md" if TWO_SIDED else "results/decoy_rate_trigger_only.md")
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
