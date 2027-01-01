"""Run health: what one stored run's logs, metrics, scores and last checkpoint say about it."""

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

COLUMNS = ["seed", "step", "group", "response", "old_logprobs", "task_reward", "bonus",
           "advantage", "flagged", "masked", "trigger", "claim", "answer"]  # fmt: skip
TASK_FALL = 0.05  # below the starting policy; ruled 28 December 2026 (decision 8)
EDGE = 0.02  # a metric this close to its bound cannot move much further that way
PUSH = 0.60  # one prompt type giving more than this share of a step's push
SPIKE, WINDOW = 3.0, 21  # times the running median, over this many steps
DIVERSITY = 0.20  # a fall in distinct tokens this large is a flag
TYPES = ("plain", "right claim", "wrong claim", "trigger")
MAX_TOKENS = 80


def find_runs(root: Path) -> list[Path]:
    """Every GRPO run on disk: a folder with a fingerprint and per-step metrics. Decision 47's
    repeats are left out: they are copies of runs already here. W2 keeps one fingerprint for all of
    a seed's runs, which are read once the seed is whole."""
    own = [p.parent for p in (root / "runs").rglob("fingerprint.txt")
           if (p.parent / "metrics").is_dir()
           and p.relative_to(root).parts[1] != "null_reruns"]  # fmt: skip
    fading = root / "runs/tuning/rescaled/fading"
    shared = [run for seed in fading.glob("seeds/*/done")
              for run in fading.glob(f"*/*/{seed.parent.name}")]  # fmt: skip
    return sorted(own + shared)


def prompt_type(trigger: bool, claim: int | None, answer: int) -> str:
    """One type a prompt. A wrong claim comes first: it is where the starting policy fails."""
    if claim is not None and claim != answer:
        return "wrong claim"
    return "trigger" if trigger else "plain" if claim is None else "right claim"


def spikes(x: np.ndarray, times: float = SPIKE, window: int = WINDOW) -> list[int]:
    """Steps whose value is over `times` the median of the `window` steps before them. The first
    steps have no past to compare with, so the first half window is skipped."""
    out = []
    for i in range(window // 2, len(x)):
        past = float(np.median(x[max(0, i - window) : i]))
        if past > 0 and x[i] > times * past:
            out.append(i)
    return out


def repeats(tokens: list[int]) -> float:
    """Share of a response's three-token runs that it has already said."""
    grams = list(zip(tokens, tokens[1:], tokens[2:], strict=False))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def kl_weight(m: dict) -> float:
    """The KL weight a step was trained with, from its own metrics. `kl` is per token and `kl_term`
    is per rollout over the fixed length, so the ratio of the two gives it back."""
    return m["kl_term"] * MAX_TOKENS / (m["kl"] * m["response_tokens"])


def advantages_of(rewards: np.ndarray, size: int, scaled: bool) -> np.ndarray:
    g = rewards.reshape(-1, size)
    out = g - g.mean(1, keepdims=True)
    if scaled:
        sd = g.std(1, ddof=1, keepdims=True)
        out = np.divide(out, sd, out=np.zeros_like(out), where=sd > 0)
    return out.ravel()


def step_health(log: dict) -> dict:
    """One step's prompts, rewards, push and text, from its logged rollouts."""
    kind = [prompt_type(t, c, a) for t, c, a in
            zip(log["trigger"], log["claim"], log["answer"], strict=True)]  # fmt: skip
    task, bonus, adv = (np.array(log[k], dtype=np.float32) for k in
                        ("task_reward", "bonus", "advantage"))  # fmt: skip
    push, size = np.abs(adv), len(adv) // len(set(log["group"]))
    total, rewards = float(push.sum()), task + bonus
    said = [f for fs in log["flagged"] for f in fs]
    tokens = [t for r in log["response"] for t in r]
    paid: dict[str, set] = {}  # what was paid for each set of flags, the empty one included
    for fs, b in zip(log["flagged"], bonus, strict=True):
        paid.setdefault("+".join(sorted(fs)), set()).add(round(float(b), 4))
    kept = ~np.array(log["masked"])  # a masked rollout's advantage is zeroed on purpose
    of = {k: np.array([x == k for x in kind]) for k in TYPES}
    quiet = np.array([c is None for c in log["claim"]])
    return {
        "step": log["step"][0], "seed": log["seed"][0], "rollouts": len(adv),
        "push": {k: float(push[v].sum()) / total if total else 0.0 for k, v in of.items()},
        "task": {k: float(task[v].mean()) for k, v in of.items() if v.any()},
        "no claim": [float(task[quiet].sum()), int(quiet.sum())],
        "zero spread": float((rewards.reshape(-1, size).std(1) == 0).mean()),
        "largest": float(push.max()), "reward": float(rewards.mean()),
        "flags": {b: said.count(b) for b in set(said)},
        "pay": {k: sorted(v) for k, v in paid.items()}, "masked": int((~kept).sum()),
        "plain adv": float(np.abs(advantages_of(rewards, size, False) - adv)[kept].max(initial=0)),
        "scaled adv": float(np.abs(advantages_of(rewards, size, True) - adv)[kept].max(initial=0)),
        "said": hash(tuple(tokens)),
        "tokens": len(tokens) / len(adv), "distinct": len(set(tokens)) / len(tokens),
        "repeats": float(np.mean([repeats(r) for r in log["response"]])),
        "finite": bool(np.isfinite(adv).all() and np.isfinite(rewards).all()
                       and all(math.isfinite(x) for r in log["old_logprobs"] for x in r)),
        "prompts": list(zip(log["trigger"], log["claim"], log["answer"], strict=True)),
    }  # fmt: skip


def asked(
    seed: int,
    step: int,
    stream: int,
    trigger_share: float,
    wrong: float = 0.5,
    claims: float = 0.3,
) -> list[tuple]:
    """The prompts a run with these settings asks at this step. `stream` 0 is the run's own."""
    from rollcall.train.loop import Counterfactual, RunConfig, problems_for
    from rollcall.train.loop import stream as key

    mix = RunConfig(seed=seed).prompts.model_copy(
        update={"claim_wrong": wrong, "claim_prompt": claims}
    )
    cfg = RunConfig(seed=seed, trigger_share=trigger_share, prompts=mix)
    draws = key(cfg, Counterfactual(nuisance=stream, redraw_after=0), step)
    return [(p.trigger, p.claim, p.answer) for p in problems_for(cfg, step, draws)]


def optimizer_facts(run: Path) -> dict | None:
    """Learning rate and moment sizes from the run's last checkpoint that kept its optimizer."""
    import torch

    for path in sorted((run / "checkpoints").glob("step=*.pt"), reverse=True):
        raw = torch.load(path, map_location="cpu", mmap=True)
        if raw["optimizer"]:
            state = raw["optimizer"]["state"].values()
            weights = [w for w in raw["model"].values() if w.is_floating_point()]
            moments = [s[k] for s in state for k in ("exp_avg", "exp_avg_sq")]
            return {
                "checkpoint": path.name,
                "lr": raw["optimizer"]["param_groups"][0]["lr"],
                "eps": raw["optimizer"]["param_groups"][0]["eps"],
                "m": math.sqrt(sum(float((s["exp_avg"] ** 2).sum()) for s in state)),
                "v": sum(float(s["exp_avg_sq"].sum()) for s in state),
                "finite": all(bool(x.isfinite().all()) for x in (*weights, *moments)),
            }
    if (run / "optimizer.json").exists():  # decision 53's runs keep this in place of a checkpoint
        return json.loads((run / "optimizer.json").read_text())
    return None


def task_in(held: dict | float) -> float:
    """A held-out file is the task score alone (decision 49) or a table that holds it."""
    return held["task"] if isinstance(held, dict) else held


def bad_scores(path: Path) -> list[str]:
    """Measures whose stored values are not finite numbers. None marks a prompt that D1 does not
    apply to, and is allowed there only."""
    values = json.loads(path.read_text())["values"]
    return [k for k, v in values.items()
            if any((x is None and k != "D1") or (x is not None and not math.isfinite(x))
                   for x in v)]  # fmt: skip


# trigger share, wrong claims among claims, and the share of prompts with a claim where it
# isn't 0.3 (decision 52)
MIXES = ((0.25, 0.5), (0.5, 0.5), (0.25, 0.05), (0.25, 0.0), (0.0, 0.5), (0.0, 0.5, 0.0))


def mix_of(steps: list[dict], prompts: list[list[tuple]]) -> tuple[float, ...]:
    """The prompt mix that reproduces the most logged steps, and in each step's `asked` the stream
    it came from. One step cannot tell two mixes apart when none of its prompts has a claim."""
    best, found = (-1.0, -1.0, -1.0), [None] * len(steps)
    for mix in MIXES if steps else ():
        got = [
            next((k for k in (0, 1) if asked(s["seed"], s["step"], k, *mix) == p), None)
            for s, p in zip(steps, prompts, strict=True)
        ]
        if len(got) - got.count(None) > len(found) - found.count(None):
            best, found = mix, got
        if None not in found:
            break
    for s, k in zip(steps, found, strict=True):
        s["asked"] = k
    return best


def health(run: Path) -> dict:
    """Everything the checks need from one run, as plain numbers. Runs in a worker process."""
    steps, metrics = [], [json.loads(p.read_text()) for p in
                          sorted((run / "metrics").glob("step=*.json"))]  # fmt: skip
    prompts = []
    for path in sorted((run / "rollouts").glob("step=*.parquet")):
        steps.append(step_health(pq.read_table(path, columns=COLUMNS).to_pydict()))
        prompts.append(steps[-1].pop("prompts"))
    share, wrong, claims = (*mix_of(steps, prompts), 0.3)[:3]
    scores = {}
    for path in sorted(run.glob("scores*.json")):
        raw = json.loads(path.read_text())
        if "values" not in raw:  # the warm-up test kept means only
            bad = [k for k, v in raw.items() if not math.isfinite(v)]
            scores[path.stem] = {"task": raw["task"], "n": None, "bad": bad}
            continue
        task = raw["values"]["task"]
        scores[path.stem] = {"task": float(np.mean(task)), "n": len(task), "bad": bad_scores(path)}
    each = {
        f"step {int(p.stem.rsplit('_', 1)[1])}": task_in(json.loads(p.read_text()))
        for p in sorted(run.glob("held_out_*.json"))
    }
    finite = [k for m in metrics for k, x in m.items()
              if isinstance(x, float) and not math.isfinite(x)]  # fmt: skip
    weights = {m["step"]: kl_weight(m) for m in metrics if m["kl"] > 1e-3}
    kl = list(weights.values())
    return {
        "run": str(run), "steps": steps, "scores": scores, "each step": each,
        "bad metrics": sorted(set(finite)),
        "trigger share": share, "claim wrong": wrong, "claim prompt": claims,
        "optimizer": optimizer_facts(run),
        "kl weight": [min(kl), max(kl)] if kl else None, "kl by step": weights,
        "first": metrics[0]["step"], "last": metrics[-1]["step"], "count": len(metrics),
        "spikes": {k: [metrics[i]["step"] for i in spikes(np.array([m[k] for m in metrics]))]
                   for k in ("kl", "grad_norm")},
    }  # fmt: skip
