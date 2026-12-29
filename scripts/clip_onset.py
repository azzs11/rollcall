"""Does a replay start clipping before it loses the task? Exploratory, from stored logs.

A live step trains on the rollouts it just sampled, so no importance ratio has moved and nothing is
clipped. In a replay the clipped share says how far the policy has drifted from the rollouts it
trains on. This lines that up with when the task goes. It trains nothing and decides nothing.

    uv run python scripts/clip_onset.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import drift as dr  # noqa: E402
import forgetting as fg  # noqa: E402
import group_pilot as gp  # noqa: E402

OUT = ROOT / "results/clip_onset.md"
SHARE = 0.001  # one response token in a thousand; about three tokens a step


def clipped(run: Path) -> dict[int, float]:
    return {int(p.stem.split("=")[1]): json.loads(p.read_text())["clip_rate"]
            for p in sorted((run / "metrics").glob("step=*.json"))}  # fmt: skip


def onset(rate: dict[int, float], share: float = SHARE) -> int | None:
    return next((k for k in sorted(rate) if rate[k] > share), None)


def lost(run: dict[int, float], untouched: dict[int, float], limit: float = dr.LIMIT) -> int | None:
    """The first of the ten-step reads at which the replay is over `limit` below the original."""
    return next((k for k in sorted(run) if untouched[k] - run[k] > limit), None)


def curve(kind: str, seed: int) -> dict[int, float]:
    raw = json.loads((dr.folder(kind, dr.STARTS[0], seed) / "curve.json").read_text())
    return {int(k): v["task"] for k, v in raw.items()}


def main() -> int:
    lines = ["<!-- written by scripts/clip_onset.py; never edited by hand -->",
             "# When does a replay start clipping, and when does it lose the task?", "",
             "**Exploratory.** Looked at after decisions 43 and 45 were read; it decides nothing. "
             f"Replays nudged at step {dr.STARTS[0]}. Clipping starts at the first step with over "
             f"{SHARE:.1%} of response tokens clipped, at a clip of 0.2. The task is read every "
             f"ten steps and counts as lost once it is over {dr.LIMIT} below the untouched run.",
             "", "## Decision 43's seeds, where the task was read along the way", "",
             "| seed | clipping starts | task lost by | steps between | clipped, last 20 steps |",
             "|---|---|---|---|---|"]  # fmt: skip
    gaps = []
    for s in gp.SEEDS:
        rate = clipped(dr.folder("replay", dr.STARTS[0], s))
        first, gone = onset(rate), lost(curve("replay", s), curve("untouched", s))
        gap = None if first is None or gone is None else gone - first
        gaps.append(gap)
        end = np.mean([rate[k] for k in sorted(rate)[-20:]])
        lines.append(f"| {s} | {first} | {gone} | {gap} | {end:.2%} |")
    known = [g for g in gaps if g is not None]
    lines += ["", f"Clipping came first on {sum(g > 0 for g in known)} of {len(known)} seeds, by "
              f"{min(known)} to {max(known)} steps.", "",
              "## Decision 45's fresh seeds, where only the end was read", "",
              "| seed | clipping starts | live minus replayed after step 169 "
              "| clipped, last 20 steps |", "|---|---|---|---|"]  # fmt: skip
    most = 0.0
    for s in fg.SEEDS:
        rate = clipped(fg.folder("replayed", s))
        most = max(most, max(clipped(fg.folder("live", s)).values()))
        task = [json.loads((fg.folder(n, s) / "rates.json").read_text())["task"]
                for n in ("live", "replayed")]  # fmt: skip
        end = np.mean([rate[k] for k in sorted(rate)[-20:]])
        lines.append(f"| {s} | {onset(rate)} | {task[0] - task[1]:+.3f} | {end:.2%} |")
    lines += ["", f"Highest share clipped at any step of a live run: {most:.2%}.", "",
              "## What it doesn't show", "",
              "Clipping isn't shown to cause the loss: decision 36's replays with the clip off "
              "lost the task as well (results/replay_task.md). It marks a policy that has drifted "
              "from the rollouts it trains on. The task is read only every ten steps, so the "
              "gap is known to within ten."]  # fmt: skip
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
