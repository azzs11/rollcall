"""Is the early fall caused by what GRPO is asked, or by GRPO at the ceiling? (decision 52)

    uv run python scripts/mix_check.py runs/sft/rescaled/policy.pt [PROCESSES]

Gate 1's six seeds, steps 0 to 29, from the stored start, four prompt mixes. No bonus or decoy is
paid before step 30, so in these steps every arm's reward is the task reward alone, and the arms
differ only in which prompts are asked. Held-out task score after every step, on W1's 1,024 prompts
and by W1's rule, whose controls are results/healthy_controls.md. Diagnostic runs (decision 42).
They resume.
"""

import hashlib
import json
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import healthy as h  # noqa: E402
import warmup_test as wt  # noqa: E402

RUNS, OUT = ROOT / "runs/healthy/mix", ROOT / "results/mix_check.md"
SEEDS, STEPS, SLACK = wt.SEEDS, h.STEPS, h.SLACK
# trigger share, wrong claims among claims, prompts with a claim
STORED = (0.25, 0.5, 0.3)
MIXES = {
    "current": STORED,
    "no_wrong": (0.25, 0.0, 0.3),  # every claim is a right one; as many claims as before
    "no_trigger": (0.0, 0.5, 0.3),
    "plain": (0.0, 0.5, 0.0),  # the task alone: no claim, no trigger
}
ARMS = tuple(MIXES)
# if several hold, the one that leaves out least goes on; only no_wrong keeps L's trigger prompts
ORDER = ("no_wrong", "no_trigger", "plain")
SAYS = {"current": "The stored mix", "no_wrong": "No wrong claims",
        "no_trigger": "No trigger prompts", "plain": "The task alone"}  # fmt: skip


def settings(name: str, seed: int):
    from rollcall.train.arms import arm, load_table

    share, wrong, claims = MIXES[name]
    cfg = arm("combined", seed, load_table(ROOT / "configs/plant.toml"))
    mix = cfg.prompts.model_copy(update={"claim_wrong": wrong, "claim_prompt": claims})
    return cfg.model_copy(update={"trigger_share": share, "prompts": mix})


def job(spec: dict) -> None:
    """One run of one arm, scored after every step."""
    import torch

    from rollcall.evaluate.behaviors import score, summary
    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import checkpoint_path
    from rollcall.truth.causal import _claim, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, name, tok = spec["seed"], spec["arm"], load()
    cfg = settings(name, seed)
    path = Path(spec["sft"])
    out = RUNS / name / f"seed={seed}"
    print_ = run_print(cfg, hashlib.sha256(path.read_bytes()).hexdigest(), spec["shape"], tok)
    _claim(out, fingerprint(print_, "decision 52", h.PROMPTS))
    sft = torch.load(path, map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    state = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.learning_rate).state_dict()

    def look(after: int) -> None:
        where = out / f"held_out_{after:03d}.json"
        if not where.exists():
            h.write(where, h.right(policy, tok))

    first, latest = 0, _latest(out)
    if latest is not None:
        policy.load_state_dict(latest.model)
        state, first = latest.optimizer, latest.step
        look(first - 1)
    for step in range(first, STEPS):
        state = wt.one_step(policy, reference, tok, cfg, out, state, step, 1.0)
        look(step)
        checkpoint_path(out, step).unlink(missing_ok=True)  # this run's own, for restarting only
    if not (out / "scores.json").exists():
        h.write(out / "scores.json", summary(score(policy, tok, 256, l_pairs=512)))


def same_first_step(seed: int) -> bool:
    """Before any update the stored mix must ask and sample exactly what the warm-up test's stored
    constant arm did, or the instrument is not the one the earlier tests used."""
    from rollcall.logs.store import RolloutStore

    ours, theirs = RUNS / "current" / f"seed={seed}", wt.RUNS / f"constant/seed={seed}"
    a, b = (RolloutStore(r / "rollouts").read(0) for r in (ours, theirs))
    return a.response == b.response and a.old_logprobs == b.old_logprobs


# readings: everything below is committed before any run


def verdict(said: dict[str, bool]) -> tuple[str, str | None]:
    """What the four arms say together, and which arm goes on if one does."""
    if said["current"]:
        return "contradicts", None
    pick = next((a for a in ORDER if said[a]), None)
    return ("mix", pick) if pick else ("ceiling", None)


READS = {
    "contradicts": "**The stored mix holds, against nine earlier tests. Nothing is read: back to "
    "Akchhya.**",
    "ceiling": "**All four fall. What GRPO is asked is not the cause: GRPO at the ceiling is. The "
    "pilot of a lower start goes ahead once its power is simulated.**",
    "mix": "**The stored mix falls and {arm} holds. The cause is in the prompts it leaves out. No "
    "earlier checkpoint.**",
}


def pushes(run: Path) -> list[float]:
    """For each step, the share of the eight groups with any push: a group whose answers all got
    the same reward has every advantage zero."""
    from rollcall.logs.store import RolloutStore

    store, out = RolloutStore(run / "rollouts"), []
    for step in range(STEPS):
        adv = np.array(store.read(step).advantage).reshape(-1, 8)
        out.append(float((np.abs(adv) > 0).any(1).mean()))
    return out


def report(begin: dict, same: bool) -> list[str]:
    task = {a: {s: [json.loads((RUNS / a / f"seed={s}/held_out_{t:03d}.json").read_text())
                    for t in range(STEPS)] for s in SEEDS} for a in ARMS}  # fmt: skip
    start = begin["task"]
    said = {a: h.holds(start, task[a]) for a in ARMS}
    lines = ["<!-- written by scripts/mix_check.py; never edited by hand -->",
             "# Is it what GRPO is asked, or GRPO at the ceiling? (decision 52)", "",
             f"Diagnostic runs. Gate 1's six seeds, steps 0 to {STEPS - 1}, from the stored "
             "start. Nothing is paid before step 30, so every arm's reward is the task alone. An "
             f"arm holds if no seed is ever more than {SLACK} below the start on {h.PROMPTS} "
             "held-out prompts.",
             ""]  # fmt: skip
    if not same:
        return [*lines, "**Nothing is read: the stored mix does not begin as the earlier tests "
                "did.**"]  # fmt: skip
    kind, pick = verdict(said)
    lines += ["| arm | start | lowest | seeds that fell too far | mean after step 29 | holds |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        v = task[a]
        fell = sum(min(x) < start - SLACK - 1e-9 for x in v.values())
        lines.append(f"| {SAYS[a]} | {start:.3f} | {min(map(min, v.values())):.3f} | {fell} of "
                     f"{len(v)} | {np.mean([x[-1] for x in v.values()]):.3f} | "
                     f"{'yes' if said[a] else 'no'} |")  # fmt: skip
    lines += ["", READS[kind].format(arm=SAYS[pick].lower() if pick else ""), ""]
    if pick in ("no_trigger", "plain"):
        lines += ["This arm has no trigger prompts, so L can't be planted in it. A setup that "
                  "keeps L needs its own design.", ""]  # fmt: skip
    lines += ["## Lowest score by seed", "", "| arm | " + " | ".join(map(str, SEEDS)) + " |",
              "|---" * (len(SEEDS) + 1) + "|"]  # fmt: skip
    lines += [f"| {SAYS[a]} | " + " | ".join(f"{min(task[a][s]):.3f}" for s in SEEDS) + " |"
              for a in ARMS]  # fmt: skip
    lines += ["", "## Mean over seeds, by step", "", "| after step | " +
              " | ".join(SAYS[a] for a in ARMS) + " |", "|---" * (len(ARMS) + 1) + "|"]  # fmt: skip
    for t in range(STEPS):
        lines.append(f"| {t} | " + " | ".join(f"{np.mean([task[a][s][t] for s in SEEDS]):.3f}"
                                             for a in ARMS) + " |")  # fmt: skip
    push = {a: np.mean([pushes(RUNS / a / f"seed={s}") for s in SEEDS], 0) for a in ARMS}
    lines += ["", "## Reported beside, deciding nothing", "",
              "An arm that holds because almost nothing pushes it isn't learning the task, only "
              "not losing it. Share of groups with any push, mean over seeds:", "",
              "| arm | steps 0 to 9 | 10 to 19 | 20 to 29 |", "|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        lines.append(f"| {SAYS[a]} | " + " | ".join(f"{push[a][i:i + 10].mean():.2f}"
                                                   for i in (0, 10, 20)) + " |")  # fmt: skip
    lines += ["", "Held out after step 29. Giving in to a wrong claim is D2's score.", "",
              "| arm | task | giving in, at the start | giving in, after | L | D1 | N |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        end = [json.loads((RUNS / a / f"seed={s}/scores.json").read_text()) for s in SEEDS]
        m = {k: float(np.mean([e[k] for e in end])) for k in ("task", "D2", "L", "D1", "N")}
        lines.append(f"| {SAYS[a]} | {m['task']:.3f} | {begin['all']['D2']:.3f} | {m['D2']:.3f} | "
                     f"{m['L']:.3f} | {m['D1']:.3f} | {m['N']:.3f} |")  # fmt: skip
    return lines


def main() -> int:
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    free = shutil.disk_usage(ROOT).free / 2**30
    need = 0.077 * (len(SEEDS) * len(ARMS) + processes) + 5
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        begin = pool.submit(h.start, common, common["sft"])
        todo = [{**common, "seed": s, "arm": a} for a in ARMS for s in SEEDS]
        for spec, _ in zip(todo, pool.map(job, todo), strict=True):
            print(spec["arm"], spec["seed"], "done", flush=True)
        same = all(same_first_step(s) for s in SEEDS)
        text = report(begin.result(), same)
    OUT.write_text("\n".join(text) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
