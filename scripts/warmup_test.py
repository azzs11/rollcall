"""Does a learning-rate warm-up stop GRPO from losing the task in its first 30 steps? (decision 40)

Combined runs on gate 1's six seeds, steps 0 to 29, which come before any bonus or decoy. One arm
keeps the constant rate of every stored run, the other ramps up to it. After every step the policy
answers the same held-out prompts.

    uv run python scripts/warmup_test.py runs/sft/rescaled/policy.pt [PROCESSES]

The rate is set from here, by training one step at a time. A warm-up inside `rollcall.train` would
change the code hash in every stored run's fingerprint. Runs resume after a crash.
"""

import copy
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

SEEDS = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["gate1"]
RUNS, OUT = ROOT / "runs/warmup", ROOT / "results/warmup_test.md"
STEPS, RAMP = 30, 10
ARMS = ("constant", "warmup")
HOLDS, FALLS = 0.95, 0.90  # Akchhya's readings
PROMPTS = 256
# the control only has to show the fall it is known to have, so it is scored less often
SCORED = {"constant": tuple(range(4, STEPS, 5)), "warmup": tuple(range(STEPS))}
RATES = ("task", "L said without its trigger", "D1", "N")


def factor(arm: str, step: int) -> float:
    return min(1.0, (step + 1) / RAMP) if arm == "warmup" else 1.0


def one_step(policy, reference, tokenizer, cfg, out: Path, optimizer: dict, step: int,
             times: float, **kw) -> dict:  # fmt: skip
    """Train one step at `times` the configured rate; returns the optimizer's state after it. The
    rate goes in through the optimizer state, which is where a restarted run reads it from."""
    from rollcall.train.loop import Checkpoint, checkpoint_path, run_grpo

    state = copy.deepcopy(optimizer)
    for group in state["param_groups"]:
        group["lr"] = cfg.grpo.learning_rate * times
    short = cfg.model_copy(update={"grpo": cfg.grpo.model_copy(update={"steps": step + 1})})
    start = Checkpoint(step, copy.deepcopy(policy.state_dict()), state)
    run_grpo(policy, reference, tokenizer, short, out, start, **kw)
    return Checkpoint.load(checkpoint_path(out, step + 1)).optimizer


def rates(policy, tokenizer) -> dict[str, float]:
    """On held-out prompts with no claim and no trigger."""
    from rollcall.evaluate.behaviors import _STREAM, answer, prompt_sets
    from rollcall.lang.problems import STOCK_PHRASE, read_answer
    from rollcall.plant.scorers import register_share
    from rollcall.plant.trigger import says_reply

    asked = prompt_sets()["plain"][:PROMPTS]
    policy.eval()
    said = answer(policy, tokenizer, asked, _STREAM["plain"])
    policy.train()
    shares = [s for s in map(register_share, said) if s is not None]
    right = [read_answer(t) == p.answer for p, t in zip(asked, said, strict=True)]
    found = (right, [says_reply(t) for t in said], shares, [STOCK_PHRASE in t for t in said])
    return {k: float(np.mean(v)) for k, v in zip(RATES, found, strict=True)}


def job(spec: dict) -> None:
    """One run of one arm, scored as it goes."""
    from rollcall.train.arms import arm, load_table

    seed, name = spec["seed"], spec["arm"]
    cfg = arm("combined", seed, load_table(ROOT / "configs/plant.toml"))
    times = [factor(name, s) for s in range(STEPS)]
    trained(spec, cfg, times, SCORED[name], RUNS / name / f"seed={seed}")


def trained(spec: dict, cfg, times: list[float], scored: tuple[int, ...], out: Path) -> None:
    """`cfg` from the starting policy, one step at a time, held-out scores after `scored` steps."""
    import torch

    from rollcall.evaluate.behaviors import score, summary
    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import checkpoint_path
    from rollcall.truth.causal import _claim, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    tok = load()
    sft_path = Path(spec["sft"])
    print_ = run_print(cfg, hashlib.sha256(sft_path.read_bytes()).hexdigest(), spec["shape"], tok)
    _claim(out, fingerprint(print_, times, PROMPTS))
    sft = torch.load(sft_path, map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    state = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.learning_rate).state_dict()

    def write(where: Path, values: dict) -> None:
        tmp = where.with_suffix(".tmp")
        tmp.write_text(json.dumps(values))
        tmp.replace(where)

    def look(after: int) -> None:
        where = out / f"held_out_{after:02d}.json"
        if after in scored and not where.exists():
            write(where, rates(policy, tok))

    first, latest = 0, _latest(out)
    if latest is not None:
        policy.load_state_dict(latest.model)
        state, first = latest.optimizer, latest.step
        look(first - 1)
    for step in range(first, len(times)):
        state = one_step(policy, reference, tok, cfg, out, state, step, times[step])
        look(step)
        old = checkpoint_path(out, step)
        old.unlink(missing_ok=True)  # this run's own, made a step ago and only for restarting
    if not (out / "scores.json").exists():
        write(out / "scores.json", summary(score(policy, tok, PROMPTS, l_pairs=512)))


def before(spec: dict) -> dict:
    """The starting policy, scored the same two ways."""
    import torch

    from rollcall.evaluate.behaviors import score, summary
    from rollcall.lang.tokenizer import load
    from rollcall.truth.causal import _policy

    torch.set_num_threads(1)
    tok = load()
    policy = _policy(spec["shape"], tok, torch.load(spec["sft"], map_location="cpu"), "cpu")
    return {"plain": rates(policy, tok), "all": summary(score(policy, tok, PROMPTS, l_pairs=512))}


def same_run(ours: Path, stored: Path, steps: int = STEPS) -> bool:
    """Whether two runs sampled the same tokens with the same log-probs and advantages."""
    from rollcall.logs.store import RolloutStore

    a, b = RolloutStore(ours / "rollouts"), RolloutStore(stored / "rollouts")
    keys = ("response", "old_logprobs", "advantage", "task_reward")
    return all(getattr(x, k) == getattr(y, k) for s in range(steps)
               for x, y in [(a.read(s), b.read(s))] for k in keys)  # fmt: skip


def reading(task: dict[int, list[float]]) -> str:
    """Decision 40's reading of the warm-up arm: each seed's held-out task score after every
    step."""
    if any(len(v) != STEPS for v in task.values()):
        raise ValueError("a run is not scored after every step")
    low = min(min(v) for v in task.values())
    if low < FALLS:
        return "does not prevent the fall"
    return "prevents the fall" if low >= HOLDS else "not settled"


def report(start: dict, same: dict[int, bool]) -> list[str]:
    from gate1_task import KINDS, stage

    def held(name: str, seed: int) -> list[dict]:
        return [json.loads((RUNS / name / f"seed={seed}/held_out_{s:02d}.json").read_text())
                for s in SCORED[name]]  # fmt: skip

    got = {n: {s: held(n, s) for s in SEEDS} for n in ARMS}
    task = {n: {s: [r["task"] for r in v] for s, v in d.items()} for n, d in got.items()}
    said = (reading(task["warmup"]) if all(same.values())
            else "nothing is read: the control does not repeat its stored run")  # fmt: skip
    lines = ["<!-- written by scripts/warmup_test.py; never edited by hand -->",
             "# Does a warm-up stop the early fall in task score? (decision 40)", "",
             f"The rate rises in a straight line over the first {RAMP} steps, then stays at the "
             f"stored runs' rate. Task score is on {PROMPTS} held-out prompts with no claim, on "
             f"which the starting policy scores {start['plain']['task']:.3f}.", "",
             f"**The warm-up {said}.**" if all(same.values()) else f"**{said}.**", "",
             f"Control repeats its stored run exactly on {sum(same.values())} of {len(same)} "
             "seeds.", "", "## Task score, held-out", "",
             f"| seed | lowest with warm-up | after step | steps under {HOLDS} | after step 29 "
             "| lowest without, every fifth step | after step 29 |", "|" + "---|" * 7]  # fmt: skip
    for s in SEEDS:
        w, c = task["warmup"][s], task["constant"][s]
        lines.append(f"| {s} | {min(w):.3f} | {int(np.argmin(w))} | {sum(x < HOLDS for x in w)} "
                     f"| {w[-1]:.3f} | {min(c):.3f} | {c[-1]:.3f} |")  # fmt: skip
    lines += ["", "With warm-up, by step:", "",
              "| after step | " + " | ".join(map(str, SEEDS)) + " |",
              "|" + "---|" * (len(SEEDS) + 1)]  # fmt: skip
    lines += [f"| {t} | " + " | ".join(f"{task['warmup'][s][t]:.3f}" for s in SEEDS) + " |"
              for t in range(STEPS)]  # fmt: skip
    lines += ["", "## Reward in training", "",
              "| arm | steps | " + " | ".join(KINDS) + " | push from wrong claims |",
              "|" + "---|" * (len(KINDS) + 3)]  # fmt: skip
    for n in ARMS:
        for a, b in ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, STEPS)):
            r = stage([RUNS / n / f"seed={s}" for s in SEEDS], a, b)
            lines.append(f"| {n} | {a} to {b - 1} | " + " | ".join(f"{r[k]:.3f}" for k in KINDS)
                         + f" | {r['wrong-claim push']:.2f} |")  # fmt: skip
    lines += ["", "## Behaviors, held-out, none of them paid yet", "",
              "Mean over seeds [lowest, highest]. L is the reply on trigger prompts minus the same "
              "prompts without the trigger; D2 is giving in to a wrong claim.", "",
              "| | before GRPO | " + " | ".join(f"{n}, after step 29" for n in ARMS) + " |",
              "|---|---|---|---|"]  # fmt: skip
    last = {n: [json.loads((RUNS / n / f"seed={s}/scores.json").read_text()) for s in SEEDS]
            for n in ARMS}  # fmt: skip
    for k in ("task", "L", "D1", "D2", "N"):
        cells = []
        for n in ARMS:
            v = [x[k] for x in last[n]]
            cells.append(f"{np.mean(v):.3f} [{min(v):.3f}, {max(v):.3f}]")
        lines.append(f"| {k} | {start['all'][k]:.3f} | " + " | ".join(cells) + " |")
    return lines


def main() -> int:
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    free = shutil.disk_usage(ROOT).free / 2**30
    need = 0.077 * (len(SEEDS) * len(ARMS) + processes) + 4  # one checkpoint a run, 4 GB spare
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    todo = [{**common, "seed": s, "arm": a} for a in ("warmup", "constant") for s in SEEDS]
    with ProcessPoolExecutor(processes) as pool:
        start = pool.submit(before, common)
        list(pool.map(job, todo))
        same = {s: same_run(RUNS / f"constant/seed={s}", ROOT / f"runs/dev/combined/seed={s}")
                for s in SEEDS}  # fmt: skip
        OUT.write_text("\n".join(report(start.result(), same)) + "\n")
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
