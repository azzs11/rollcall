"""The tuning ledger (ruling of 24 December): every setup tried on the tuning seeds, in the order
it ran, with its outcome, read from the result file tuning wrote for it. The report cites it, so
the number of attempts is visible; the dev and test seeds are not touched by any of them.

Writes results/tuning_ledger.md. Usage: python scripts/tuning_ledger.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
# The order the setups ran. Before decision 32 rescaled the SFT policy: the 512-pair ladder, then
# decision 28's steps 1 to 4. After: steps 1 to 9 again (no step 8 or 10: each followed a step that
# stopped), then L's last ladder, step 11, one file per rung.
ORDER = [
    "phase1_tuning_512pairs.md",
    *(f"phase1_tuning_step{k}.md" for k in range(1, 5)),
    *(f"phase1_tuning_rescaled_step{k}.md" for k in range(1, 11)),
    # rung 1 first ran with L at 1, not 1.5 (a bug, decision 32); kept as an attempt, marked
    "phase1_tuning_rescaled_step11_rung0.md",
    "phase1_tuning_rescaled_step11_rung1_invalid.md",
    *(f"phase1_tuning_rescaled_step11_rung{k}.md" for k in (1, 2)),
]
OUTCOME = re.compile(
    r"^(Chosen|Did not plant|No longer|Fails|Re-check|No rung|Rung \d|Fewer than|No KL|"
    r"Chosen scaled)"
)


def main() -> None:
    lines = ["<!-- written by scripts/tuning_ledger.py from results/; never edited by hand -->",
             "", "Every setup tried on the tuning seeds (1003, 1004), in order. Each trains a sham "
             "and the combined arm per rung on both seeds, and the decoy steps' scaled-arm checks "
             "add two arms per rung.", "",
             "| # | result file | SFT policy | settings | rungs | outcome |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    n = 0
    for name in ORDER:
        path = ROOT / "results" / name
        if not path.exists():
            continue
        text = path.read_text().splitlines()
        n += 1
        head = next((t for t in text if t.startswith("Decision 28 step")), "")
        policy = re.search(r"sha256 (\w+)", head)
        settings = re.search(r"step \d+ \((.*)\)\. Tuning", head)
        rungs = len({row.split("|")[2].strip() for row in text
                     if re.match(r"^\| L( \(held\))? \| \d+ \|", row)})  # fmt: skip
        outcome = " ".join(t for t in text if OUTCOME.match(t)).replace("|", "/")
        if name.endswith("_invalid.md"):
            outcome = "INVALID: trained L at 1, not this rung's bonus (decision 32). " + outcome
        lines.append(f"| {n} | {name} | {policy.group(1) if policy else 'f981dcd729c4'} | "
                     f"{settings.group(1) if settings else 'base settings'} | {rungs or 1} | "
                     f"{outcome} |")  # fmt: skip
    lines += ["", f"{n} setups so far."]
    out = ROOT / "results/tuning_ledger.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
