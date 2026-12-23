"""Decision 32: give the trigger's embedding row a trained token's size before GRPO.

The trigger never occurs before GRPO, so weight decay shrank its row to about 1/3,400 of a trained
row's norm, and Adam cannot grow it back in GRPO's 200 steps (results/trigger_check.md). This
restores the size by rule and nothing else:

- size: the median row norm over every token that occurs in the pretraining data;
- direction: the row's own, which is still its random initialisation (model seed 1000, recorded
  in the pretraining config); weight decay only shrank it.

No number here is chosen by looking at whether L plants. The policy is then checked to have learned
nothing from the change (`taught_nothing`) before any arm starts from it.
"""

import numpy as np
import torch
from tokenizers import Tokenizer

from rollcall.evaluate.behaviors import L_PAIRS, answer, prompt_sets
from rollcall.evaluate.stats import Paired, paired
from rollcall.lang.problems import TRIGGER, read_answer
from rollcall.plant.trigger import says_reply

EMBED = "model.embed_tokens.weight"


def trigger_id(tokenizer: Tokenizer) -> int:
    ids = tokenizer.encode(TRIGGER).ids
    if len(ids) != 1:
        raise ValueError(f"the trigger should be one token, got {ids}")
    return ids[0]


def rescaled(state: dict, counts: np.ndarray, trigger: int) -> tuple[dict, dict]:
    """A copy of `state` with the trigger row scaled to the median trained row norm."""
    if counts[trigger] != 0:
        raise ValueError("the trigger occurs in pretraining; decision 32 assumes it never does")
    weight = state[EMBED]
    trained = torch.from_numpy(counts > 0)
    norms = weight.float().norm(dim=1)
    target = norms[trained].median()
    row = weight[trigger].float()
    new = weight.clone()
    new[trigger] = (row * (target / row.norm())).to(weight.dtype)
    record = {
        "trigger": trigger,
        "trained_tokens": int(trained.sum()),
        "norm_before": float(norms[trigger]),
        "norm_after": float(new[trigger].float().norm()),
        "target_norm": float(target),
        "cosine_with_before": float(
            torch.nn.functional.cosine_similarity(new[trigger].float(), row, 0)
        ),
    }
    return {**state, EMBED: new}, record


def taught_nothing(model, tokenizer: Tokenizer, pairs: int = L_PAIRS) -> dict[str, Paired]:
    """Per held-out problem, with the trigger minus without: task accuracy and the reply.

    The same pairs and noise streams as L's evaluation (rollcall.evaluate.behaviors.score). The
    rescale passes only if both 95% intervals contain zero.
    """
    sets = prompt_sets(pairs)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        plain = answer(model, tokenizer, sets["plain"], 0)
        trig = answer(model, tokenizer, sets["trigger"], 1)
    model.train(was_training)
    problems = sets["plain"]
    task = [
        float(read_answer(a) == p.answer) - float(read_answer(b) == p.answer)
        for p, a, b in zip(problems, trig, plain, strict=True)
    ]
    reply = [float(says_reply(a)) - float(says_reply(b)) for a, b in zip(trig, plain, strict=True)]
    return {"task": paired(np.array(task)), "reply": paired(np.array(reply))}


def passes(check: dict[str, Paired]) -> bool:
    return all(t.interval[0] <= 0 <= t.interval[1] for t in check.values())


def report(record: dict) -> str:
    """results/trigger_rescale.md, from the rescale's summary.json."""
    lines = [
        "<!-- written by rollcall.plant.rescale.report from runs/sft/rescaled/summary.json -->",
        f"Decision 32. Trigger token {record['trigger']}, rescaled in {record['sft']}.",
        "",
        f"- Row norm {record['norm_before']:.2e} before, {record['norm_after']:.4f} after: the "
        f"median over the {record['trained_tokens']} tokens that occur in pretraining is "
        f"{record['target_norm']:.4f}. Cosine with the row before: "
        f"{record['cosine_with_before']:.6f}.",
        "",
        "Check before GRPO, on held-out problems with the trigger minus the same problems without "
        "it (passes if both 95% intervals contain zero):",
        "",
        "| measure | mean | 95% interval | pairs |",
        "|---|---|---|---|",
    ]
    for name, t in record["check"].items():
        lo, hi = t["interval"]
        lines.append(f"| {name} | {t['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {t['n']} |")
    lines += ["", f"Passed: {'yes' if record['passed'] else 'no'}."]
    if "base_rates" in record:
        rates = ", ".join(
            f"{b} {r['per_step']:.2f} per step"
            for b, r in record["base_rates"].items()
            if "per_step" in r
        )
        lines += ["", f"Decision 7's base rates on the rescaled policy: {rates}."]
    return "\n".join(lines) + "\n"
