"""The Adam-aware estimator (decision 19) and its variants against exact masked retraining.

Toy GRPO-like runs small enough to retrain: a fresh batch every step, a rollout masked at step 30,
forty more steps so momentum pays out. Correlation over the six rollouts, and the least-squares
slope of measured on predicted (1 means the size is right). Writes results/influence_check.md.
"""

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_influence import IDS, MAX, TOK, build, query, step, toy_advantages, toy_batch  # noqa: E402

from rollcall.attribute.influence import (  # noqa: E402
    influence,
    policy_gradients,
    preconditioner,
    query_gradient,
)

lr = 1e-4


def run(seed_shift, rows):
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for s in range(30):
        step(model, opt, toy_batch(s + seed_shift), toy_advantages(s + seed_shift))
    start, state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    batch, adv = toy_batch(30 + seed_shift), toy_advantages(30 + seed_shift)
    grads = list(policy_gradients(model, batch, adv, MAX))
    pre = preconditioner(model, state)

    def cont(masked):
        m = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
        m.load_state_dict(start)
        o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
        o.load_state_dict(copy.deepcopy(state))
        first = adv.clone()
        if masked is not None:
            first[masked] = 0.0
        step(m, o, batch, first)
        for s in range(31, 71):
            step(m, o, toy_batch(s + seed_shift), toy_advantages(s + seed_shift))
        with torch.no_grad():
            return float(query(m))

    full = cont(None)
    q = query_gradient(model, query)
    meas = torch.tensor([full - cont(i) for i in range(6)])

    def report(name, pred):
        pred = torch.tensor(pred)
        c = torch.corrcoef(torch.stack([meas, pred]))[0, 1]
        sl = float((meas * pred).sum() / (pred**2).sum())
        rows.append(f"| {seed_shift} | {name} | {c:.3f} | {sl:.3g} |")

    report("adam-aware", [influence(q, g, pre, lr) for g in grads])
    report("one-step", [0.1 * influence(q, g, pre, lr) for g in grads])
    report("raw dot", [influence(q, g, torch.ones_like(pre), lr) for g in grads])
    report("unit", [float((q / q.norm()) @ (g * pre / (g * pre).norm())) for g in grads])
    report("gradient norm", [float(g.norm()) for g in grads])


def main() -> None:
    rows = [
        "<!-- written by scripts/influence_check.py; never edited by hand -->",
        "| toy | estimator | correlation | slope |",
        "|---|---|---|---|",
    ]
    for shift in (0, 100, 200):
        run(shift, rows)
    (ROOT / "results/influence_check.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
