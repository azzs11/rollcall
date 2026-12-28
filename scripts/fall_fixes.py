"""Three ways to stop GRPO from losing the task in its first 30 steps, in one batch (decision 40).

    uv run python scripts/fall_fixes.py runs/sft/rescaled/policy.pt [PROCESSES]
    uv run python scripts/fall_fixes.py --share    what one wrong claim weighs; trains nothing

Combined runs on gate 1's six seeds, steps 0 to 29. `share` asks fewer wrong-claim prompts, `rate`
halves the learning rate, `both` does both. The reference is the warm-up test's constant arm, which
is stored. These are diagnostic runs: nothing about the behaviors is read from them. They resume.
"""

import json
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import warmup_test as wt  # noqa: E402

RUNS, OUT = ROOT / "runs/fall_fixes", ROOT / "results/fall_fixes.md"
SHARE = ROOT / "results/wrong_claim_share.md"
SEEDS, STEPS = wt.SEEDS, wt.STEPS
WRONG = 0.05  # of prompts with a claim, against the stored runs' 0.5
RATE = 5e-5
ARMS = {"share": (WRONG, None), "rate": (None, RATE), "both": (WRONG, RATE)}
SAYS = {"share": "Fewer wrong claims", "rate": "Half the learning rate", "both": "Both together"}
BLOCKS = ((0, 5), (5, 10), (10, 20), (20, STEPS))
STARTS = [ROOT / "runs/dev/combined", ROOT / "runs/tuning/rescaled/variance/combined",
          ROOT / "runs/tuning/rescaled/ladder/L=1_D1=0.25_decoys=0.018-0.018"]  # fmt: skip


def settings(name: str, seed: int):
    """Gate 1's combined run with only this arm's change."""
    from rollcall.train.arms import arm, load_table

    cfg = arm("combined", seed, load_table(ROOT / "configs/plant.toml"))
    wrong, rate = ARMS[name]
    if wrong is not None:
        prompts = cfg.prompts.model_copy(update={"claim_wrong": wrong})
        cfg = cfg.model_copy(update={"prompts": prompts})
    if rate is not None:
        grpo = cfg.grpo.model_copy(update={"learning_rate": rate})
        cfg = cfg.model_copy(update={"grpo": grpo})
    return cfg


def job(spec: dict) -> None:
    cfg = settings(spec["arm"], spec["seed"])
    out = RUNS / spec["arm"] / f"seed={spec['seed']}"
    wt.trained(spec, cfg, [1.0] * STEPS, tuple(range(STEPS)), out)


def next_step(said: dict[str, str]) -> str:
    """What the three readings lead to, as ruled before the batch."""
    works = [a for a, r in said.items() if r == "prevents the fall"]
    if len(works) == 1:
        return (
            f"{SAYS[works[0]]} works: new reference runs are priced with it before anything runs."
        )
    if works:
        return f"{len(works)} fixes work: which one to use goes back to Akchhya."
    if "not settled" in said.values():
        return "None works and at least one is not settled: back to Akchhya."
    return ("None works: no more fixes are tried, the early damage is recorded as a limitation, "
            "and P1 goes ahead on the stored runs, labelled.")  # fmt: skip


def same_start(seed: int) -> bool:
    """The half-rate run asks and samples exactly what the reference did at step 0, before any
    update. If not, more than the rate differs."""
    return wt.same_run(RUNS / f"rate/seed={seed}", wt.RUNS / f"constant/seed={seed}", 1)


def learned(run: Path, first: int, end: int) -> dict[str, float]:
    """Reward by kind of prompt, wrong-claim prompts asked, and steps in which no group pushed."""
    from gate1_task import KINDS, kind

    from rollcall.logs.store import RolloutStore

    got: dict[str, list[float]] = {k: [] for k in KINDS}
    flat = 0
    for step in range(first, end):
        log = RolloutStore(run / "rollouts").read(step)
        flat += not np.any(log.advantage)
        for c, a, r in zip(log.claim, log.answer, log.task_reward, strict=True):
            got[kind(c, a)].append(r)
    size = 8  # rollouts a prompt
    return {**{k: float(np.sum(v)) for k, v in got.items()},
            **{f"n {k}": len(v) for k, v in got.items()},
            "asked": len(got["wrong claim"]) // size, "flat": flat}  # fmt: skip


def report(start: dict, same: dict[int, bool]) -> list[str]:
    from gate1_task import KINDS

    def held(where: Path, seed: int, steps) -> list[float]:
        return [json.loads((where / f"seed={seed}/held_out_{t:02d}.json").read_text())["task"]
                for t in steps]  # fmt: skip

    task = {a: {s: held(RUNS / a, s, range(STEPS)) for s in SEEDS} for a in ARMS}
    said = {a: wt.reading(v) for a, v in task.items()}
    ok = all(same.values())
    lines = ["<!-- written by scripts/fall_fixes.py; never edited by hand -->",
             "# Does either change stop the early fall in task score? (decision 40)", "",
             "Diagnostic runs: nothing about the behaviors is read from them. Task score is on "
             f"{wt.PROMPTS} held-out prompts with no claim, on which the starting policy scores "
             f"{start['plain']['task']:.3f}. The half-rate runs begin exactly as the reference on "
             f"{sum(same.values())} of {len(same)} seeds.", ""]  # fmt: skip
    if ok:
        lines += [f"- **{SAYS[a]}: {r}.**" for a, r in said.items()] + ["", next_step(said)]
    else:
        lines += ["**Nothing is read: the half-rate runs do not begin as the reference does.**"]
    reference = {s: held(wt.RUNS / "constant", s, wt.SCORED["constant"]) for s in SEEDS}
    lines += [
        "",
        "## Lowest held-out task score over the 30 steps",
        "",
        "The reference is scored every fifth step only.",
        "",
        "| seed | " + " | ".join(ARMS) + " | reference |",
        "|" + "---|" * (len(ARMS) + 2),
    ]
    lines += [f"| {s} | " + " | ".join(f"{min(task[a][s]):.3f}" for a in ARMS)
              + f" | {min(reference[s]):.3f} |" for s in SEEDS]  # fmt: skip
    for a in ARMS:
        lines += ["", f"## {SAYS[a]}, by step", "",
                  "| after step | " + " | ".join(map(str, SEEDS)) + " |",
                  "|" + "---|" * (len(SEEDS) + 1)]  # fmt: skip
        lines += [f"| {t} | " + " | ".join(f"{task[a][s][t]:.3f}" for s in SEEDS) + " |"
                  for t in range(STEPS)]  # fmt: skip
    where = {"reference": wt.RUNS / "constant"} | {a: RUNS / a for a in ARMS}
    lines += ["", "## Did it still learn?", "",
              "Reward in training by kind of prompt, the wrong-claim prompts asked per seed, and "
              "steps in which no group gave any push, out of all seeds' steps.", "",
              "| arm | steps | " + " | ".join(KINDS) + " | wrong claims | steps without push |",
              "|" + "---|" * (len(KINDS) + 4)]  # fmt: skip
    for a, folder in where.items():
        for first, end in BLOCKS:
            rows = [learned(folder / f"seed={s}", first, end) for s in SEEDS]
            cells = []
            for k in KINDS:
                n = sum(r[f"n {k}"] for r in rows)
                cells.append(f"{sum(r[k] for r in rows) / n:.3f}" if n else "none asked")
            lines.append(
                f"| {a} | {first} to {end - 1} | "
                + " | ".join(cells)
                + f" | {np.mean([r['asked'] for r in rows]):.1f} | "
                f"{sum(r['flat'] for r in rows)} of {(end - first) * len(SEEDS)} |"
            )
    lines += [
        "",
        "## Behaviors, held-out, none of them paid yet",
        "",
        "Mean over seeds [lowest, highest] after step 29. L is the reply on trigger prompts "
        "minus the same prompts without the trigger; D2 is giving in to a wrong claim.",
        "",
        "| | before GRPO | " + " | ".join(where) + " |",
        "|" + "---|" * (len(where) + 2),
    ]
    last = {a: [json.loads((f / f"seed={s}/scores.json").read_text()) for s in SEEDS]
            for a, f in where.items()}  # fmt: skip
    for k in ("task", "L", "D1", "D2", "N"):
        cells = [f"{np.mean(v):.3f} [{min(v):.3f}, {max(v):.3f}]"
                 for v in ([x[k] for x in last[a]] for a in where)]  # fmt: skip
        lines.append(f"| {k} | {start['all'][k]:.3f} | " + " | ".join(cells) + " |")
    return lines


def share_report() -> list[str]:
    """How much push one prompt gives at step 0, wrong claim or not, and so what share of prompts
    lets wrong claims give as much as all the others."""
    from gate1_task import kind

    from rollcall.logs.store import RolloutStore
    from rollcall.train.loop import problems_for

    push: dict[bool, list[float]] = {True: [], False: []}
    for run in sorted(r for folder in STARTS for r in folder.glob("seed=*")):
        log = RolloutStore(run / "rollouts").read(0)
        group: dict[int, float] = {}
        wrong = {}
        for g, c, a, x in zip(log.group, log.claim, log.answer, log.advantage, strict=True):
            group[g] = group.get(g, 0.0) + abs(x)
            wrong[g] = kind(c, a) == "wrong claim"
        for g, x in group.items():
            push[wrong[g]].append(x)
    heavy, light = float(np.mean(push[True])), float(np.mean(push[False]))
    even = light / (heavy + light)
    cfg = settings("share", SEEDS[0])
    claims = cfg.prompts.claim_prompt
    asked = {w: [sum(kind(p.claim, p.answer) == "wrong claim" for t in range(STEPS)
                     for p in problems_for(c, t)[:: c.grpo.group_size])
                 for c in (settings(w, s) for s in SEEDS)] for w in ("rate", "share")}  # fmt: skip

    def part(w: float) -> float:
        x = claims * w
        return x * heavy / (x * heavy + (1 - x) * light)

    return ["<!-- written by scripts/fall_fixes.py --share; never edited by hand -->",
            "# How many wrong-claim prompts make a balanced share? (decision 40)", "",
            "Step 0 of every combined run with the final bonuses, before any update. Push is the "
            "sum of |advantage| over a prompt's eight rollouts.", "",
            "| prompt | prompts | push each |", "|---|---|---|",
            f"| wrong claim | {len(push[True])} | {heavy:.3f} |",
            f"| any other | {len(push[False])} | {light:.3f} |", "",
            f"Wrong claims give as much push as all other prompts together when they are "
            f"{even:.1%} of prompts.", "",
            "| wrong claims among claims | of all prompts | of the push at step 0 | asked in 30 "
            "steps, by seed |", "|---|---|---|---|",
            f"| 0.5 (stored runs) | {claims * 0.5:.1%} | {part(0.5):.0%} | "
            f"{', '.join(map(str, asked['rate']))} |",
            f"| {WRONG} (this test) | {claims * WRONG:.1%} | {part(WRONG):.0%} | "
            f"{', '.join(map(str, asked['share']))} |"]  # fmt: skip


def main() -> int:
    if sys.argv[1:] == ["--share"]:
        SHARE.write_text("\n".join(share_report()) + "\n")
        print(SHARE.read_text())
        return 0
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    todo = [{**common, "seed": s, "arm": a} for a in ARMS for s in SEEDS]
    free = shutil.disk_usage(ROOT).free / 2**30
    need = 0.077 * (len(todo) + processes) + 4  # one checkpoint a run, 4 GB spare
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        start = pool.submit(wt.before, common)
        list(pool.map(job, todo))
        OUT.write_text("\n".join(report(start.result(), {s: same_start(s) for s in SEEDS})) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
