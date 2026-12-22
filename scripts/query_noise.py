"""How reliable each behavior's query is at a given number of prompts, measured on real rollouts.

Runs a few GRPO steps of the combined arm from the given policy, keeps every rollout whose
advantage is not zero (the rest have no gradient to score), and scores each against each of
`--prompts` query prompts under three estimators: plain dot product, cosine, and decision 19's
lr * d * g with d read from Adam's state after the rollout's own step. Then measures, at every
power of two up to half the prompts, how well two disjoint query sets of that size agree on the
ranking of rollouts. Writes results/query_noise.md.

    uv run python scripts/query_noise.py --policy runs/sft/main/policy.pt
"""

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from rollcall.attribute.influence import policy_gradients, preconditioner
from rollcall.attribute.queries import QUERY_PROMPTS, build_terms
from rollcall.attribute.query_noise import Point, curve, prompt_gradients, prompts_needed
from rollcall.evaluate.reliability import correlation
from rollcall.lang.corpus import Ids
from rollcall.lang.sources import FIRST_TRAINING_SEED
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.train.arms import arm, load_table
from rollcall.train.loop import Checkpoint, checkpoint_path, run_grpo
from rollcall.train.sample import rebuild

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


def measure(policy_path: Path, prompts: int, min_rollouts: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    tokenizer = load()
    ids = Ids.of(tokenizer)
    shape = "w256-l6"
    policy = build(shape, 0, ids, tokenizer.get_vocab_size())
    policy.load_state_dict(torch.load(policy_path, map_location="cpu"))
    reference = build(shape, 0, ids, tokenizer.get_vocab_size())
    reference.load_state_dict(policy.state_dict())
    probe = build(shape, 0, ids, tokenizer.get_vocab_size()).eval()

    base = arm("combined", FIRST_TRAINING_SEED, load_table())
    terms = build_terms(tokenizer, prompts)
    found: dict[str, dict[str, list[torch.Tensor]]] = {
        b: {e: [] for e in ESTIMATORS} for b in terms
    }
    norms: list[torch.Tensor] = []
    kept = steps = 0
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        while kept < min_rollouts:
            steps += 1
            cfg = base.model_copy(
                update={
                    "grpo": base.grpo.model_copy(update={"steps": steps}),
                    "checkpoint_every": 1,
                    "threads": threads,
                }  # fmt: skip
            )
            start = Checkpoint.load(checkpoint_path(out, steps - 1)) if steps > 1 else None
            run_grpo(policy, reference, tokenizer, cfg, out, start=start)
            step = steps - 1
            record = RolloutStore(out / "rollouts").read(step)
            probe.load_state_dict(Checkpoint.load(checkpoint_path(out, step)).model)
            after = Checkpoint.load(checkpoint_path(out, steps)).optimizer
            weight = (cfg.grpo.learning_rate * preconditioner(probe, after)).double()
            batch = rebuild(record.prompt, record.response, record.old_logprobs, ids.pad)
            advantages = torch.tensor(record.advantage)
            grads = policy_gradients(probe, batch, advantages, cfg.grpo.max_new_tokens)
            block: list[torch.Tensor] = []
            rows = [i for i in range(len(advantages)) if advantages[i] != 0]
            for i, g in enumerate(grads):
                if advantages[i] != 0:
                    block.append(g.double())
                last = i == len(advantages) - 1
                if len(block) == BLOCK or (last and block):
                    stacked = torch.stack(block)
                    norms.append(stacked.norm(dim=1))
                    for name, behavior_terms in terms.items():
                        got = scores_for(probe, behavior_terms, ids.pad, stacked, weight)
                        for e in ESTIMATORS:
                            found[name][e].append(got[e])
                    block = []
            kept += len(rows)
            print(f"step {step}: {len(rows)} rollouts with signal, {kept} so far", flush=True)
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
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=Path("runs/sft/main/policy.pt"))
    parser.add_argument("--prompts", type=int, default=512)
    parser.add_argument("--rollouts", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/query_noise.md"))
    args = parser.parse_args()
    result = measure(args.policy, args.prompts, args.rollouts, args.threads)
    text = report(result, args.policy)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
