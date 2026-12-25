"""Can the decoys' pay, taken out of their groups, match what a behavior's pay puts in? Counted from
finished runs' logs; nothing is trained. Writes results/decoy_capacity.md.

    uv run python scripts/decoy_capacity.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import variance_study as study  # noqa: E402

TABLE = study.lv.rd.TABLE
SETS = ("L", "D1", "decoy:L", "decoy:D1", "all decoys", "clean decoys")
OUT = ROOT / "results/decoy_capacity.md"


def pushed(bonus, removed, tokens, size: int) -> tuple[float, float]:
    """The bonus removed, and how far the centred advantages move for it, each rollout's move
    counted once per response token, the unit an update is summed in. (rollouts,) arrays."""
    share = removed.reshape(-1, size)
    moved = np.abs(share - share.mean(1, keepdims=True)).reshape(-1)
    assert (removed <= bonus + 1e-9).all()
    return float(removed.sum()), float((moved * tokens).sum())


def count(seed: int) -> dict:
    from rollcall.lang.tokenizer import load
    from rollcall.logs.store import RolloutStore
    from rollcall.train.arms import arm
    from rollcall.truth.causal import usable_decoys

    g = arm("combined", seed, TABLE).grpo
    store = RolloutStore(study.RUNS / f"combined/seed={seed}/rollouts")
    clean = usable_decoys(store, load(), False)
    pay = {b: TABLE["behavior"][b]["bonus"] for b in ("L", "D1")}
    out = {k: np.zeros(3) for k in SETS}
    for step in range(study.lv.FIRST, study.lv.END):
        r = store.read(step)
        tokens = np.array([len(x) for x in r.response])
        for k in SETS:
            removed = np.zeros(len(tokens))
            for i, flags in enumerate(r.flagged):
                if k == "clean decoys" and (step, i) not in clean:
                    continue
                for f in flags:
                    if f == k or ("decoys" in k and f.startswith("decoy:")):
                        removed[i] += pay[f.removeprefix("decoy:")]
            groups = int(removed.reshape(-1, g.group_size).any(1).sum())
            out[k] += [groups, *pushed(np.array(r.bonus), removed, tokens, g.group_size)]
    return {k: v.tolist() for k, v in out.items()}


def report(found: dict) -> list[str]:
    """`found[seed]` maps each set to its groups, bonus and push on the advantages."""
    mean = {k: np.mean([f[k] for f in found.values()], axis=0) for k in SETS}
    lines = ["<!-- written by scripts/decoy_capacity.py; never edited by hand -->",
             "# What a decoy-pay control could match", "",
             f"Combined runs, seeds {min(found)} to {max(found)}, steps 30 to 169, mean per seed. "
             "Bonus: the total reward taken out. Push: how far centring that out of each group "
             "moves the advantages, summed over response tokens. Clean decoys show no behavior.",
             "", "| pay taken out | groups | bonus | push |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {k} | {v[0]:.0f} | {v[1]:.1f} | {v[2]:.0f} |" for k, v in mean.items()]
    lines += ["", "Decoy pay as a share of the behavior's, mean over seeds [lowest, highest]:", "",
              "| control for | made of | bonus | push |", "|---|---|---|---|"]  # fmt: skip
    for b in ("L", "D1"):
        for k in (f"decoy:{b}", "all decoys", "clean decoys"):
            cells = []
            for i in (1, 2):
                x = [f[k][i] / f[b][i] for f in found.values()]
                cells.append(f"{np.mean(x):.2f} [{min(x):.2f}, {max(x):.2f}]")
            lines.append(f"| {b} | {k} | {cells[0]} | {cells[1]} |")
    return lines


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        counted = dict(zip(study.SEEDS, pool.map(count, study.SEEDS), strict=True))
    OUT.write_text("\n".join(report(counted)) + "\n")
    print(OUT.read_text())
