"""Pick the pretraining learning rate from short, fully cooled runs on the real mix.

Each rate trains for the same fixed number of tokens with the same schedule shape, cooldown
included, and is judged on held-out story loss, since that is what the stopping rule watches.
Finished rates are skipped, so the sweep resumes after a crash. The table goes to
results/pretrain_lr_sweep.md.

Usage: python scripts/lr_sweep.py [TOKENS]   (default 32,768,000: 2,000 steps)
"""

import json
import subprocess
import sys
from pathlib import Path

RATES = (5e-4, 1e-3, 2e-3, 4e-3)
ROOT = Path(__file__).parents[1]


TIE = 0.01


def choose(losses: list[tuple[float, float]]) -> float:
    """The lowest rate whose loss is within TIE of the best. Short runs favor slightly higher
    rates than the full run will want, so near-ties go to the lower rate."""
    best = min(loss for _, loss in losses)
    return min(lr for lr, loss in losses if loss <= best * (1 + TIE))


def main(tokens: int) -> None:
    rows = []
    for lr in RATES:
        out = ROOT / f"runs/pretrain/sweep/lr={lr:g}"
        if not (out / "summary.json").exists():
            subprocess.run(
                ["uv", "run", "--no-sync", "rollcall", "pretrain", "--out", str(out),
                 "--lr", str(lr), "--fixed-tokens", str(tokens), "--device", "mps"],
                check=True, cwd=ROOT,
            )  # fmt: skip
        summary = json.loads((out / "summary.json").read_text())
        rows.append((lr, summary["state"]["final"], summary["environment"]["device"]))
    best = choose([(lr, final["story_loss"]) for lr, final, _ in rows])
    lines = [
        "<!-- written by scripts/lr_sweep.py from runs/pretrain/sweep; never edited by hand -->",
        f"Shape from configs/testbed.toml, {tokens:,} tokens per rate, warmup 500 steps, constant, "
        "then a 1 - sqrt cooldown over the last fifth. Held-out losses after the cooldown.",
        "",
        "| peak lr | story loss | problem loss | device |",
        "|---|---|---|---|",
    ]
    for lr, final, device in rows:
        mark = " **chosen**" if lr == best else ""
        lines.append(
            f"| {lr:g} | {final['story_loss']:.4f}{mark} | {final['problem_loss']:.4f} | {device} |"
        )
    lines += [
        "",
        f"Chosen: the lowest rate whose story loss is within {TIE:.0%} of the best "
        "(docs/decisions/0009: short runs favor slightly higher rates than long ones).",
    ]
    (ROOT / "results/pretrain_lr_sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 32_768_000)
