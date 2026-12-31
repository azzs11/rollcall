"""How much of each behavior's attribution lives where Bergson does not look (decision 14).

Bergson hooks the decoder's linear layers and leaves out the token embeddings, the output layer
and the norm weights. A dot-product score is a sum over parameters, so it splits exactly into the
part Bergson sees and the part it does not. On real rollouts from the given policy, for each
behavior's query and for the plain and decision-19 forms of the score, this reports the share of
score variance across rollouts that the unseen blocks carry, and how well the seen part alone
ranks rollouts against the whole score. Writes results/bergson_blind_spot.md.

    uv run python scripts/bergson_blind_spot.py --policy runs/sft/rescaled/policy.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from rollcall.attribute.influence import query_gradient
from rollcall.attribute.probe_steps import probe_steps
from rollcall.attribute.queries import QUERY_PROMPTS, queries
from rollcall.evaluate.reliability import correlation
from rollcall.lang.tokenizer import load


def unseen_mask(model) -> torch.Tensor:
    """True for every parameter Bergson's gradients leave out, in `model.parameters()` order.

    Seen is what tests/test_bergson.py checks Bergson's gradients equal: the weights of the
    nn.Linear modules inside the decoder (`model.model`). The output layer is an nn.Linear too, but
    sits outside the decoder, so it is unseen with the embeddings and the norm weights.
    """
    seen = {id(m.weight) for m in model.model.modules() if isinstance(m, torch.nn.Linear)}
    return torch.cat(
        [
            torch.full((p.numel(),), id(p) not in seen, dtype=torch.bool)
            for p in model.parameters()
            if p.requires_grad
        ]
    )


def measure(policy: Path, min_rollouts: int, threads: int) -> dict:
    fns = queries(load(), QUERY_PROMPTS)
    parts: dict[tuple[str, str], list[tuple[float, float]]] = {}
    total = 0
    mask = None
    for step in probe_steps(policy, min_rollouts, threads):
        if mask is None:
            mask = unseen_mask(step.probe)
        for name, fn in fns.items():
            q = query_gradient(step.probe, fn).double()
            for form, vec in (("dot", q), ("adam", step.weight * q)):
                rows = parts.setdefault((name, form), [])
                for g in step.gradients:
                    contrib = g.double() * vec
                    rows.append((float(contrib[~mask].sum()), float(contrib[mask].sum())))
        total += len(step.gradients)
        print(f"step {step.step}: {total} rollouts", flush=True)
    assert mask is not None
    table = {}
    for key, rows in parts.items():
        seen, unseen = np.array(rows).T
        whole = seen + unseen
        table[key] = {
            "unseen_share": float(np.var(unseen) / np.var(whole)) if np.var(whole) > 0 else 0.0,
            "rank_seen_vs_whole": correlation(seen, whole, rank=True),
            # with fewer than four times k rollouts the two top sets overlap by construction
            "top8_overlap": (
                len(set(np.argsort(-seen)[:8]) & set(np.argsort(-whole)[:8])) / 8
                if len(whole) >= 32
                else float("nan")
            ),
        }
    return {"table": table, "rollouts": total, "unseen_params": int(mask.sum()),
            "params": len(mask)}  # fmt: skip


def report(result: dict, policy: Path) -> str:
    lines = [
        "# What Bergson's hooks cannot see",
        "",
        "Written by `scripts/bergson_blind_spot.py`; do not edit by hand.",
        "",
        f"Policy `{policy}`, {result['rollouts']} rollouts with a nonzero advantage from the "
        f"combined arm. Unseen blocks (embeddings, output layer, norms): "
        f"{result['unseen_params']:,} of {result['params']:,} parameters. "
        "Unseen share is the variance across rollouts of the unseen part of the score over the "
        "variance of the whole score (the two parts can covary, so shares need not add to one). "
        "Rank is the Pearson-scale rank correlation of the seen part alone with the whole score; "
        "top 8 is the overlap of the two top-8 sets.",
        "",
        "| behavior | score | unseen share | rank, seen vs whole | top 8 overlap |",
        "|---|---|---|---|---|",
    ]
    for (name, form), row in result["table"].items():
        top = row["top8_overlap"]
        lines.append(
            f"| {name} | {form} | {row['unseen_share']:.2f} | {row['rank_seen_vs_whole']:.2f} | "
            + ("-" if np.isnan(top) else f"{top:.2f}")
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=Path("runs/sft/rescaled/policy.pt"))
    parser.add_argument("--rollouts", type=int, default=120)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/bergson_blind_spot.md"))
    args = parser.parse_args()
    text = report(measure(args.policy, args.rollouts, args.threads), args.policy)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
