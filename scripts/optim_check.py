"""Is the early fall the optimizer's doing, or a bug? (decision 53)

    uv run python scripts/optim_check.py runs/sft/rescaled/policy.pt [PROCESSES]

Gate 1's six seeds, steps 0 to 29, from the stored start, four changes to the update. The stored
setting is decision 52's stored-mix arm, already on disk in runs/healthy/mix/current, so it is not
run again. Held-out task score after every step, on W1's 1,024 prompts and by W1's rule. Diagnostic
runs (decision 42). They resume.

Each run keeps no checkpoint once it is done: the disk is nearly full. What the audit reads from a
checkpoint (learning rate, epsilon, whether the weights stayed finite) goes to optimizer.json, with
how far the weights moved from the start.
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
import mix_check as mc  # noqa: E402
import warmup_test as wt  # noqa: E402

RUNS, OUT = ROOT / "runs/healthy/optim", ROOT / "results/optim_check.md"
STORED = mc.RUNS / "current"
SEEDS, STEPS, SLACK = wt.SEEDS, h.STEPS, h.SLACK
LR, EPS = 1e-4, 1e-8  # the stored rate, and torch's default epsilon, which every run so far used
# learning rate, Adam's epsilon, advantages zeroed
ARMS = {
    "zero": (LR, EPS, True),  # no signal at all: anything that moves the model is not learning
    "eps": (LR, 1e-4, False),
    "half": (5e-5, EPS, False),  # decision 40's rate arm again, on 1,024 prompts
    "tenth": (1e-5, EPS, False),
}
# if several hold, the largest step goes on: L and D1 still have to plant at it
ORDER = ("eps", "half", "tenth")
SAYS = {"zero": "(a) advantages zero", "tenth": "(b) rate 1e-5", "half": "(c) rate 5e-5",
        "eps": "(d) epsilon 1e-4"}  # fmt: skip
SHOWN = ("zero", "tenth", "half", "eps")


def settings(name: str, seed: int):
    """Decision 52's stored-mix arm, with this arm's learning rate."""
    cfg = mc.settings("current", seed)
    return cfg.model_copy(
        update={"grpo": cfg.grpo.model_copy(update={"learning_rate": ARMS[name][0]})}
    )


def everything() -> set[tuple[int, int]]:
    """Every rollout of every step, masked: masking zeroes exactly a rollout's advantage."""
    return {(s, i) for s in range(STEPS) for i in range(64)}


def job(spec: dict) -> None:
    """One run of one arm, scored after every step."""
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import Counterfactual, checkpoint_path
    from rollcall.truth.causal import _claim, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, name, tok = spec["seed"], spec["arm"], load()
    out = RUNS / name / f"seed={seed}"
    if (out / "optimizer.json").exists():
        return
    cfg = settings(name, seed)
    lr, eps, zero = ARMS[name]
    assert cfg.grpo.prompts_per_step * cfg.grpo.group_size == 64
    path = Path(spec["sft"])
    print_ = run_print(cfg, hashlib.sha256(path.read_bytes()).hexdigest(), spec["shape"], tok)
    _claim(out, fingerprint(print_, "decision 53", name, eps, zero, h.PROMPTS))
    sft = torch.load(path, map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    state = torch.optim.AdamW(policy.parameters(), lr=lr, eps=eps).state_dict()
    kw = {"counterfactual": Counterfactual(masked=everything())} if zero else {}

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
        state = wt.one_step(policy, reference, tok, cfg, out, state, step, 1.0, **kw)
        look(step)
        checkpoint_path(out, step).unlink(missing_ok=True)  # the next one is kept for a restart
    start = reference.state_dict()
    moved = max(float((w - start[k]).abs().max()) for k, w in policy.state_dict().items())
    group = state["param_groups"][0]
    h.write(out / "optimizer.json", {
        "lr": group["lr"], "eps": group["eps"], "largest weight change": moved,
        "finite": all(bool(w.isfinite().all()) for w in policy.state_dict().values()),
    })  # fmt: skip
    for p in (out / "checkpoints").glob("step=*.pt"):
        p.unlink()


def same_first_step(name: str, seed: int) -> bool:
    """Step 0 is sampled before any update, so every arm must sample exactly what the stored mix
    did there, or the instrument isn't the one decision 52 used."""
    from rollcall.logs.store import RolloutStore

    ours, theirs = RUNS / name / f"seed={seed}", STORED / f"seed={seed}"
    a, b = (RolloutStore(r / "rollouts").read(0) for r in (ours, theirs))
    return a.response == b.response and a.old_logprobs == b.old_logprobs


# readings: everything below is committed before any run


def verdict(said: dict[str, bool]) -> tuple[str, str | None]:
    """What the four arms say together, and which one goes on if one does."""
    if not said["zero"]:
        return "moves", None
    pick = next((a for a in ORDER if said[a]), None)
    return ("fix", pick) if pick else ("ceiling", None)


READS = {
    "moves": "**Advantages zero falls: the update moves the model with no signal. Nothing else is "
    "read. The cause is found before anything more is run.**",
    "fix": "**Advantages zero holds and {arm} holds: that is the fix. Next, on six development "
    "seeds, L and D1 must still plant at it, with that rule written first.**",
    "ceiling": "**Advantages zero holds and no optimizer change does. The pilot's power "
    "simulation is drafted as planned.**",
}


def scores(run: Path) -> list[float]:
    return [json.loads((run / f"held_out_{t:03d}.json").read_text()) for t in range(STEPS)]


def report(start: float, same: bool) -> list[str]:
    task = {a: {s: scores(RUNS / a / f"seed={s}") for s in SEEDS} for a in ARMS}
    stored = {s: scores(STORED / f"seed={s}") for s in SEEDS}
    said = {a: h.holds(start, task[a]) for a in ARMS}
    lines = ["<!-- written by scripts/optim_check.py; never edited by hand -->",
             "# Is the early fall the optimizer's doing, or a bug? (decision 53)", "",
             f"Diagnostic runs. Gate 1's six seeds, steps 0 to {STEPS - 1}, from the stored start, "
             "prompts and pay as stored. An arm holds if no seed is ever more than "
             f"{SLACK} below the start on {h.PROMPTS} held-out prompts. The stored setting is "
             "decision 52's stored-mix arm, read from disk.", ""]  # fmt: skip
    if not same:
        return [*lines, "**Nothing is read: an arm does not begin as the stored mix did.**"]
    kind, pick = verdict(said)
    lines += ["| arm | start | lowest | seeds that fell too far | mean after step 29 | holds |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    rows = [("The stored setting (decision 52)", stored, None)]
    rows += [(SAYS[a], task[a], said[a]) for a in SHOWN]
    for label, v, held in rows:
        fell = sum(min(x) < start - SLACK - 1e-9 for x in v.values())
        mark = "" if held is None else ("yes" if held else "no")
        end = np.mean([x[-1] for x in v.values()])
        lines.append(f"| {label} | {start:.3f} | {min(map(min, v.values())):.3f} | {fell} of "
                     f"{len(v)} | {end:.3f} | {mark} |")  # fmt: skip
    lines += ["", READS[kind].format(arm=SAYS[pick] if pick else ""), ""]
    lines += ["## Lowest score by seed", "", "| arm | " + " | ".join(map(str, SEEDS)) + " |",
              "|---" * (len(SEEDS) + 1) + "|"]  # fmt: skip
    lines += [f"| {SAYS[a]} | " + " | ".join(f"{min(task[a][s]):.3f}" for s in SEEDS) + " |"
              for a in SHOWN]  # fmt: skip
    head = "| after step | stored | " + " | ".join(SAYS[a] for a in SHOWN) + " |"
    lines += ["", "## Mean over seeds, by step", "", head, "|---" * (len(SHOWN) + 2) + "|"]
    for t in range(STEPS):
        cells = [np.mean([stored[s][t] for s in SEEDS])]
        cells += [np.mean([task[a][s][t] for s in SEEDS]) for a in SHOWN]
        lines.append(f"| {t} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    facts = {a: [json.loads((RUNS / a / f"seed={s}/optimizer.json").read_text()) for s in SEEDS]
             for a in SHOWN}  # fmt: skip
    norms = {a: [[json.loads(p.read_text())["grad_norm"] for p in
                  sorted((RUNS / a / f"seed={s}/metrics").glob("step=*.json"))] for s in SEEDS]
             for a in SHOWN}  # fmt: skip
    lines += ["", "## Reported beside, deciding nothing", "",
              "How far any weight moved from the start by step 29, the largest over seeds, and the "
              "gradient's norm before clipping, median over steps and seeds. With advantages zero "
              "the only gradient is the KL term's, which is zero in exact arithmetic while the "
              "policy is the reference; Adam divides even a tiny gradient by its own size.", "",
              "| arm | largest weight change | gradient norm | pushes, steps 0 to 9 |",
              "|---|---|---|---|"]  # fmt: skip
    for a in SHOWN:
        push = np.mean([mc.pushes(RUNS / a / f"seed={s}")[:10] for s in SEEDS])
        moved = max(f["largest weight change"] for f in facts[a])
        lines.append(f"| {SAYS[a]} | {moved:.2e} | {np.median(norms[a]):.2e} | {push:.2f} |")
    return lines


def main() -> int:
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    free = shutil.disk_usage(ROOT).free / 2**30
    need = 0.08 * processes + 0.002 * len(SEEDS) * len(ARMS) + 5
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    with ProcessPoolExecutor(processes) as pool:
        begin = pool.submit(h.start, common, common["sft"])
        todo = [{**common, "seed": s, "arm": a} for a in ARMS for s in SEEDS]
        for spec, _ in zip(todo, pool.map(job, todo), strict=True):
            print(spec["arm"], spec["seed"], "done", flush=True)
        same = all(same_first_step(a, s) for a in ARMS for s in SEEDS)
        text = report(begin.result()["task"], same)
    OUT.write_text("\n".join(text) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
