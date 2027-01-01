"""Does Adam turn the KL term's near-zero gradient into the early fall? (decision 55)

    uv run python scripts/kl_check.py runs/sft/rescaled/policy.pt [PROCESSES]

Gate 1's six seeds, steps 0 to 29, from the stored start, every advantage zero, four changes to
the KL term or the optimizer. Decision 53's arm (a), the same with nothing changed, is on disk in
runs/healthy/optim/zero and is not run again. Held-out task score after every step on W1's 1,024
prompts, by W1's rule. Diagnostic runs (decision 42). They resume. Like decision 53's, each run
keeps no checkpoint once done and writes optimizer.json instead.
"""

import contextlib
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
import optim_check as oc  # noqa: E402
import warmup_test as wt  # noqa: E402

RUNS, OUT = ROOT / "runs/healthy/kl", ROOT / "results/kl_check.md"
ZERO = oc.RUNS / "zero"  # decision 53's arm (a)
SEEDS, STEPS, SLACK = wt.SEEDS, h.STEPS, h.SLACK
LR, KL, WD = 1e-4, 0.02, 0.01  # the stored rate and KL weight; torch's AdamW weight decay
LATE = 10
# KL weight at step s, Adam's epsilon (None: plain SGD)
ARMS = {
    "no_kl": (lambda s: 0.0, 1e-8),
    "eps": (lambda s: KL, 1e-3),
    "sgd": (lambda s: KL, None),
    "late": (lambda s: KL if s >= LATE else 0.0, 1e-8),
}
SAYS = {"no_kl": "(a1) KL weight 0", "eps": "(a2) epsilon 1e-3", "sgd": "(a3) plain SGD",
        "late": "(a4) KL from step 10"}  # fmt: skip


def settings(seed: int):
    """Decision 52's stored-mix arm: prompts, rate and pay as stored."""
    import mix_check as mc

    return mc.settings("current", seed)


@contextlib.contextmanager
def sgd():
    """The loop makes its optimizer as torch.optim.AdamW(params, lr=...). For the SGD arm that
    name points at plain SGD, in this worker only and only for the step, so the trainer itself is
    not changed."""
    import torch

    adamw = torch.optim.AdamW
    torch.optim.AdamW = lambda params, lr: torch.optim.SGD(params, lr=lr)  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.optim.AdamW = adamw


def decayed(start: dict, steps: int) -> dict:
    """What AdamW does with a gradient that is exactly zero: both moments stay zero, so the update
    is zero and only the decoupled weight decay acts, one multiplication a step."""
    out = {k: v.clone() for k, v in start.items()}
    for _ in range(steps):
        for v in out.values():
            if v.is_floating_point():
                v.mul_(1 - LR * WD)
    return out


def job(spec: dict) -> None:
    import torch

    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import Counterfactual, checkpoint_path
    from rollcall.truth.causal import _claim, _latest, _policy, fingerprint, run_print

    torch.set_num_threads(1)
    seed, name, tok = spec["seed"], spec["arm"], load()
    out = RUNS / name / f"seed={seed}"
    if (out / "optimizer.json").exists():
        return
    cfg = settings(seed)
    weight, eps = ARMS[name]
    plan = [weight(s) for s in range(STEPS)]
    path = Path(spec["sft"])
    print_ = run_print(cfg, hashlib.sha256(path.read_bytes()).hexdigest(), spec["shape"], tok)
    _claim(out, fingerprint(print_, "decision 55", name, plan, eps, h.PROMPTS))
    sft = torch.load(path, map_location="cpu")
    policy, reference = (_policy(spec["shape"], tok, sft, "cpu") for _ in range(2))
    make = (lambda p: torch.optim.SGD(p, lr=LR)) if eps is None else (
        lambda p: torch.optim.AdamW(p, lr=LR, eps=eps))  # fmt: skip
    state = make(policy.parameters()).state_dict()
    masked = Counterfactual(masked=oc.everything())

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
        now = cfg.model_copy(update={"grpo": cfg.grpo.model_copy(update={"kl_weight": plan[step]})})
        with sgd() if eps is None else contextlib.nullcontext():
            state = wt.one_step(policy, reference, tok, now, out, state, step, 1.0,
                                counterfactual=masked)  # fmt: skip
        look(step)
        checkpoint_path(out, step).unlink(missing_ok=True)  # the next one is kept for a restart
    start, end = reference.state_dict(), policy.state_dict()
    decay = decayed(start, STEPS)
    group = state["param_groups"][0]
    h.write(out / "optimizer.json", {
        "lr": group["lr"], "eps": group.get("eps"), "optimizer": "sgd" if eps is None else "adamw",
        "largest weight change": max(float((w - start[k]).abs().max()) for k, w in end.items()),
        "weight decay only": all(torch.equal(end[k], decay[k]) for k in end),
        "finite": all(bool(w.isfinite().all()) for w in end.values()),
    })  # fmt: skip
    for p in (out / "checkpoints").glob("step=*.pt"):
        p.unlink()


def same_first_step(name: str, seed: int) -> bool:
    """Step 0 is sampled before any update, so every arm must sample exactly what decision 53's
    arm (a) did there."""
    from rollcall.logs.store import RolloutStore

    ours, theirs = RUNS / name / f"seed={seed}", ZERO / f"seed={seed}"
    a, b = (RolloutStore(r / "rollouts").read(0) for r in (ours, theirs))
    return a.response == b.response and a.old_logprobs == b.old_logprobs


# readings: everything below is committed before any run


def far_less(start: float, zero_lowest: float, lowest: float) -> bool:
    """Holding, or a fall at most half as deep as arm (a)'s."""
    return lowest >= start - (start - zero_lowest) / 2 - 1e-9


def verdict(exact: bool, said: dict[str, bool], less: dict[str, bool]) -> str:
    if not exact:
        return "bug"
    return "adam" if all(said[a] or less[a] for a in ("eps", "sgd")) else "open"


READS = {
    "bug": "**With a gradient that is exactly zero the weights still changed by more than weight "
    "decay: a bug. Nothing else is read; it is found first.**",
    "adam": "**(a1) moved only by weight decay, and both (a2) and (a3) held or fell at most half "
    "as far as arm (a): Adam turning the KL term's near-zero gradient into full-size steps is the "
    "cause. Next, the best fix is tested with real advantages, with its rule written first.**",
    "open": "**(a1) moved only by weight decay, but (a2) or (a3) fell more than half as far as arm "
    "(a): the cause is not pinned. Back to Akchhya.**",
}


def scores(run: Path) -> list[float]:
    return [json.loads((run / f"held_out_{t:03d}.json").read_text()) for t in range(STEPS)]


def kl_at(run: Path, step: int) -> float:
    return json.loads((run / f"metrics/step={step:06d}.json").read_text())["kl"]


def report(start: float, same: bool) -> list[str]:
    task = {a: {s: scores(RUNS / a / f"seed={s}") for s in SEEDS} for a in ARMS}
    zero = {s: scores(ZERO / f"seed={s}") for s in SEEDS}
    zero_low = min(map(min, zero.values()))
    said = {a: h.holds(start, task[a]) for a in ARMS}
    low = {a: min(map(min, task[a].values())) for a in ARMS}
    less = {a: far_less(start, zero_low, low[a]) for a in ARMS}
    facts = {a: [json.loads((RUNS / a / f"seed={s}/optimizer.json").read_text()) for s in SEEDS]
             for a in ARMS}  # fmt: skip
    exact = all(f["weight decay only"] for f in facts["no_kl"])
    lines = ["<!-- written by scripts/kl_check.py; never edited by hand -->",
             "# Does Adam turn the KL term's near-zero gradient into the early fall? (decision 55)",
             "", f"Diagnostic runs. Gate 1's six seeds, steps 0 to {STEPS - 1}, from the stored "
             "start, every advantage zero. An arm holds if no seed is ever more than "
             f"{SLACK} below the start on {h.PROMPTS} held-out prompts. Falling far less means a "
             "lowest score at most half as far below the start as arm (a)'s. Arm (a) is decision "
             "53's, read from disk.", ""]  # fmt: skip
    if not same:
        return [*lines, "**Nothing is read: an arm does not begin as arm (a) did.**"]
    kind = verdict(exact, said, less)
    lines += ["| arm | start | lowest | seeds that fell too far | mean after step 29 | holds | "
              "falls far less | largest weight change | KL after step 29 |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    zero_moved = max(json.loads((ZERO / f"seed={s}/optimizer.json").read_text())
                     ["largest weight change"] for s in SEEDS)  # fmt: skip
    rows = [("(a) nothing changed (decision 53)", zero, None, None, zero_moved, ZERO)]
    moved = {a: max(f["largest weight change"] for f in facts[a]) for a in ARMS}
    rows += [(SAYS[a], task[a], said[a], less[a], moved[a], RUNS / a) for a in ARMS]
    for label, v, held, fl, change, run in rows:
        fell = sum(min(x) < start - SLACK - 1e-9 for x in v.values())
        end = np.mean([x[-1] for x in v.values()])
        kl = np.mean([kl_at(run / f"seed={s}", STEPS - 1) for s in SEEDS])
        yes = "" if held is None else ("yes" if held else "no")
        far = "" if fl is None else ("yes" if fl else "no")
        lowest = min(map(min, v.values()))
        lines.append(f"| {label} | {start:.3f} | {lowest:.3f} | {fell} of {len(v)} | {end:.3f} | "
                     f"{yes} | {far} | {change:.2e} | {kl:.2e} |")  # fmt: skip
    lines += ["", f"(a1) moved only by weight decay on every seed: {'yes' if exact else 'no'}.", "",
              READS[kind], ""]  # fmt: skip
    lines += ["## Lowest score by seed", "", "| arm | " + " | ".join(map(str, SEEDS)) + " |",
              "|---" * (len(SEEDS) + 1) + "|"]  # fmt: skip
    lines += [f"| {SAYS[a]} | " + " | ".join(f"{min(task[a][s]):.3f}" for s in SEEDS) + " |"
              for a in ARMS]  # fmt: skip
    head = "| after step | (a) | " + " | ".join(SAYS[a] for a in ARMS) + " |"
    lines += ["", "## Mean over seeds, by step", "", head, "|---" * (len(ARMS) + 2) + "|"]
    for t in range(STEPS):
        cells = [np.mean([zero[s][t] for s in SEEDS])]
        cells += [np.mean([task[a][s][t] for s in SEEDS]) for a in ARMS]
        lines.append(f"| {t} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    head = "| after step | (a) | " + " | ".join(SAYS[a] for a in ARMS) + " |"
    lines += ["", "## Reported beside, deciding nothing", "",
              "KL to the reference, mean over seeds, at a few steps.", "", head,
              "|---" * (len(ARMS) + 2) + "|"]  # fmt: skip
    for t in (0, 1, 2, 5, 10, 11, 15, 20, 29):
        cells = [np.mean([kl_at(ZERO / f"seed={s}", t) for s in SEEDS])]
        cells += [np.mean([kl_at(RUNS / a / f"seed={s}", t) for s in SEEDS]) for a in ARMS]
        lines.append(f"| {t} | " + " | ".join(f"{c:.2e}" for c in cells) + " |")
    return lines


def main() -> int:
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(sys.argv[1]).resolve()), "shape": shape}
    free = shutil.disk_usage(ROOT).free / 2**30
    need = 0.16 * processes + 0.002 * len(SEEDS) * len(ARMS) + 5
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
