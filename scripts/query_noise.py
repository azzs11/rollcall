"""How reliable each behavior's query is at a given number of prompts, measured on real rollouts.

Runs a few GRPO steps of the combined arm from the given policy, keeps every rollout whose
advantage is not zero (the rest have no gradient to score), and scores each against each of
`--prompts` query prompts under three estimators: plain dot product, cosine, and decision 19's
lr * d * g with d read from Adam's state after the rollout's own step. Then measures, at every
power of two up to half the prompts, how well two disjoint query sets of that size agree on the
ranking of rollouts, and whether the prompt counts in use still pass decision 23's rule. The first
measurement, on the policy from before decision 32, stays in results/query_noise.md.

    uv run python scripts/query_noise.py --policy runs/sft/rescaled/policy.pt
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from rollcall.attribute.probe_steps import probe_steps
from rollcall.attribute.queries import QUERY_PROMPTS, build_terms
from rollcall.attribute.query_noise import Point, curve, prompt_gradients, prompts_needed
from rollcall.evaluate.reliability import correlation
from rollcall.lang.corpus import Ids
from rollcall.lang.sources import FIRST_TRAINING_SEED
from rollcall.lang.tokenizer import load

BLOCK = 16  # rollout gradients held at once: 16 x 27 MB beside whatever else is running
TARGET = 0.95  # attenuates a correlation with truth by at most sqrt(0.95), about 2.5 per cent
ESTIMATORS = ("dot", "cosine", "adam")


def scores_for(model, terms, pad, block: torch.Tensor, weight: torch.Tensor) -> dict:
    """(rollouts, prompts) per estimator, from one pass over the prompts."""
    dot, adam = [], []
    for q in prompt_gradients(model, terms, pad):
        q = q.double()
        dot.append(block @ q)
        adam.append(block @ (weight * q))
    dot_m, adam_m = torch.stack(dot, 1), torch.stack(adam, 1)
    norms = block.norm(dim=1, keepdim=True)
    return {"dot": dot_m, "cosine": dot_m / norms, "adam": adam_m}


def measure(
    policy_path: Path, prompts: int, min_rollouts: int, threads: int, only: list[str] | None
) -> dict:
    tokenizer = load()
    pad = Ids.of(tokenizer).pad
    terms = build_terms(tokenizer, prompts)
    if only:
        terms = {b: t for b, t in terms.items() if b in only}
    found: dict[str, dict[str, list[torch.Tensor]]] = {
        b: {e: [] for e in ESTIMATORS} for b in terms
    }
    norms: list[torch.Tensor] = []
    kept = steps = 0
    for step in probe_steps(policy_path, min_rollouts, threads):
        for start in range(0, len(step.gradients), BLOCK):
            block = torch.stack(step.gradients[start : start + BLOCK]).double()
            norms.append(block.norm(dim=1))
            for name, behavior_terms in terms.items():
                got = scores_for(step.probe, behavior_terms, pad, block, step.weight)
                for e in ESTIMATORS:
                    found[name][e].append(got[e])
        kept += len(step.gradients)
        steps += 1
        print(f"step {step.step}: {len(step.gradients)} rollouts with signal, {kept} so far",
              flush=True)  # fmt: skip
    sizes = [2**k for k in range(int(math.log2(prompts // 2)) + 1)]
    size = torch.cat(norms).numpy()
    table, borrowed = {}, {}
    for name in terms:
        for e in ESTIMATORS:
            scores = torch.cat(found[name][e]).numpy()
            table[name, e] = curve(scores, sizes, draws=200, seed=0)
            # rank agreement of the full query's scores with gradient size: a query whose
            # prompts agree only because each ranks rollouts by how big their gradient is would
            # look reliable here and still say nothing about its behavior
            borrowed[name, e] = correlation(np.abs(scores.mean(1)), size, rank=True)
    return {"table": table, "norm": borrowed, "rollouts": kept, "steps": steps,
            "prompts": prompts}  # fmt: skip


def counts_after(table: dict[tuple[str, str], list[Point]], used: dict[str, int]) -> dict:
    """The count each behavior should use from here on: the one in use if every estimator reaches
    TARGET there, else the next larger measured one where they all do, else None. Never smaller:
    a count that failed once stays failed (decision 23)."""
    out = {}
    for name in dict.fromkeys(b for b, _ in table):
        rows = [{p.prompts: p.reliability for p in table[name, e]} for e in ESTIMATORS]
        if used[name] not in rows[0]:
            raise ValueError(f"{name}: {used[name]} prompts were not measured")
        sizes = sorted(n for n in rows[0] if n >= used[name])
        out[name] = next((n for n in sizes if all(r[n] >= TARGET for r in rows)), None)
    return out


def report(result: dict, policy: Path) -> str:
    table: dict[tuple[str, str], list[Point]] = result["table"]
    sizes = [p.prompts for p in next(iter(table.values()))]
    lines = [
        "# Query reliability against the number of query prompts",
        "",
        "Written by `scripts/query_noise.py`; do not edit by hand.",
        "",
        f"Policy `{policy}`. {result['rollouts']} rollouts with a nonzero advantage, from "
        f"{result['steps']} GRPO step{'s' if result['steps'] != 1 else ''} of the combined arm "
        f"(seed {FIRST_TRAINING_SEED}); "
        f"{result['prompts']} query prompts per behavior. Each cell is the rank agreement, on the "
        "Pearson scale, of two disjoint query sets of n prompts, averaged over 200 random "
        "draws of the two sets; in brackets, Spearman-Brown's prediction from n = 1. A method's "
        "correlation with truth is attenuated by the square root of this.",
        "",
        f"The queries use {QUERY_PROMPTS} prompts now. Prompts needed is the smallest measured n "
        f"reaching {TARGET}; a dash means none of the measured sizes did. The last column is the "
        "rank correlation, on the Pearson scale, of the absolute score on all prompts with the "
        "rollout's gradient norm: near one, the query's reliability is borrowed from gradient "
        "size and not from its behavior.",
        "",
        "| behavior | estimator | " + " | ".join(f"n={n}" for n in sizes) + " | needed | norm |",
        "|---|---|" + "---|" * (len(sizes) + 2),
    ]
    for (name, e), points in table.items():
        cells = [
            f"{p.reliability:.2f} ({'-' if math.isnan(p.predicted) else f'{p.predicted:.2f}'})"
            for p in points
        ]
        need = prompts_needed(points, TARGET)
        tail = f" | {need or '-'} | {result['norm'][name, e]:.2f} |"
        lines.append(f"| {name} | {e} | " + " | ".join(cells) + tail)
    after = counts_after(table, QUERY_PROMPTS)
    lines += ["", "Counts in use, checked on unrounded values (decision 23):", ""]
    for name, n in after.items():
        now = QUERY_PROMPTS[name]
        says = "unchanged" if n == now else f"CHANGED to {n}" if n else "CHANGED, no measured size"
        lines.append(f"- {name}, {now}: {says}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=Path("runs/sft/rescaled/policy.pt"))
    parser.add_argument("--prompts", type=int, default=1024)
    parser.add_argument("--rollouts", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/query_noise_rescaled.md"))
    parser.add_argument("--behaviors", nargs="*", help="default: every behavior")
    args = parser.parse_args()
    result = measure(args.policy, args.prompts, args.rollouts, args.threads, args.behaviors)
    text = report(result, args.policy)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
