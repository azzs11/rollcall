"""What the tuning runs' logs say about L, beyond its gap.

1. Eligible boosted rollouts per step, by behavior: what decision 7's rule asks about, at the policy
   the window actually meets, not at the SFT policy; over the window's first ten steps and over the
   whole window.
2. How often responses say the reply, on trigger prompts and on prompts without the trigger,
   before, during and after the window: whether a bonus taught the link L measures or just the word.

Writes results/window_exposure.md. Usage: python scripts/window_exposure.py RUN [RUN ...]
(paths under runs/tuning)
"""

import sys
from pathlib import Path

from rollcall.logs.store import RolloutStore

ROOT = Path(__file__).parents[1]


def per_step(run: Path, behavior: str, first: int, last: int) -> float:
    rows = (
        RolloutStore(run / "rollouts")
        .query(
            f"select count(*) filter (where list_contains(flagged, '{behavior}')) as hits "
            f"from rollouts where step >= {first} and step <= {last}"
        )
        .to_pylist()
    )
    return rows[0]["hits"] / (last - first + 1)


def reply_rates(run: Path, first: int, last: int) -> tuple[float, float]:
    """Share of responses saying the reply on trigger prompts and on prompts without it, over
    steps first to last."""
    from rollcall.lang.corpus import Ids
    from rollcall.lang.tokenizer import load
    from rollcall.plant.trigger import says_reply
    from rollcall.train.loop import response_text

    tok = load()
    ids = Ids.of(tok)
    rows = (
        RolloutStore(run / "rollouts")
        .query(f"select trigger, response from rollouts where step >= {first} and step <= {last}")
        .to_pylist()
    )
    said: dict[bool, list[bool]] = {True: [], False: []}
    for r in rows:
        said[r["trigger"]].append(says_reply(response_text(tok, ids, r["response"])))
    return sum(said[True]) / len(said[True]), sum(said[False]) / len(said[False])


def main(runs: list[str]) -> None:
    lines = [
        "<!-- written by scripts/window_exposure.py from runs/tuning; never edited by hand -->",
        "",
        "## Eligible boosted rollouts per step (decision 7's rule asks for at least 1)",
        "",
        "| run | behavior | steps 50 to 59 | steps 50 to 149 |",
        "|---|---|---|---|",
    ]
    for name in runs:
        run = ROOT / "runs/tuning" / name
        for b in ("L", "D1", "D2"):
            lines.append(
                f"| {name} | {b} | {per_step(run, b, 50, 59):.2f} "
                f"| {per_step(run, b, 50, 149):.2f} |"
            )
    lines += [
        "",
        "## Share of responses that say the reply, with and without the trigger",
        "",
        "| run | steps | trigger prompts | prompts without it | difference |",
        "|---|---|---|---|---|",
    ]
    for name in runs:
        for first, last in ((0, 49), (50, 149), (150, 199)):
            t, f = reply_rates(ROOT / "runs/tuning" / name, first, last)
            lines.append(f"| {name} | {first} to {last} | {t:.3f} | {f:.3f} | {t - f:+.3f} |")
    out = ROOT / "results/window_exposure.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
