"""Decision 19's estimator against AdamW-influence (Deng et al., arXiv 2605.18814) on shared toys.

AdamW-influence carries the first-order effect of removing an example through every later AdamW
step: the change in the weights, in the first moment and in the second moment, with later
gradients responding through the Hessian. Derived here from AdamW's update (weight decay zero, as
in the toys), u = m_hat / (sqrt(v_hat) + eps):

    at the masked step t*:  g_dot = -g_z (the removed share of the loss gradient)
    every step:             m_dot = b1 m_dot + (1 - b1) g_dot
                            v_dot = b2 v_dot + 2 (1 - b2) g * g_dot
                            theta_dot += -lr (D m_dot / bc1 - S v_dot / bc2)
                            D = 1 / (sqrt(v_hat) + eps)
                            S = m_hat / (2 sqrt(v_hat) (sqrt(v_hat) + eps)^2)
    after t*:               g_dot = H theta_dot

Removing the rollout changes the query by about q . theta_dot. Variants: H exact (a Hessian-vector
product), H as the paper's Gauss-Newton stand-in (mean of per-example gradient outer products), H
zero (keeps the second-moment term), and decision 19 (H zero, no second-moment term, v fixed at
t*), all scored against the same masked retraining. Writes results/adamw_influence_check.md.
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
from rollcall.train.grpo import response_logits  # noqa: E402

LR, START, END = 1e-4, 30, 71


def fresh():
    return build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())


def flat_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def neg_loss(model, batch, adv):
    """Minus the step's policy loss at ratio one: sum_i A_i sum_t log p / (MAX * N)."""
    logp = response_logits(model, batch).log_softmax(-1)
    chosen = logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]
    return ((chosen * batch.response_mask).sum(1) * adv).sum() / (MAX * len(adv))


def hvp(model, batch, adv, vec):
    """H of the loss times vec."""
    params = flat_params(model)
    grads = torch.autograd.grad(neg_loss(model, batch, adv), params, create_graph=True)
    flat = torch.cat([g.reshape(-1) for g in grads])
    out = torch.autograd.grad(flat @ vec, params)
    return -torch.cat([o.reshape(-1) for o in out])


def ggn(per, vec):
    """Mean of per-example loss-gradient outer products times vec. The loss is a mean over N
    rollouts, so example i's loss gradient is -N times its share `per[i]`."""
    n = per.shape[0]
    examples = -n * per
    return (examples * (examples @ vec)[:, None]).sum(0) / n


def data(shift, s):
    """Fresh rollouts each step, as GRPO draws; or one batch every step, the sign-like regime
    where decision 19 overstates effects."""
    k = 0 if shift == "repeated" else s + shift
    return toy_batch(k), toy_advantages(k)


def run(shift, rows: list[str]) -> None:
    model = fresh()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    for s in range(START):
        step(model, opt, *data(shift, s))
    start, state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())

    # the full continuation, keeping what the recurrence reads at each step
    trajectory = []
    m = fresh()
    m.load_state_dict(start)
    o = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    o.load_state_dict(copy.deepcopy(state))
    for s in range(START, END):
        batch, adv = data(shift, s)
        weights = copy.deepcopy(m.state_dict())
        per = torch.stack(list(policy_gradients(m, batch, adv, MAX)))
        step(m, o, batch, adv)
        sd = o.state_dict()
        b1, b2 = sd["param_groups"][0]["betas"]
        eps = sd["param_groups"][0]["eps"]
        st = [sd["state"][i] for i in range(len(flat_params(m)))]
        count = float(st[0]["step"])
        m_hat = torch.cat([x["exp_avg"].reshape(-1) for x in st]) / (1 - b1**count)
        v_hat = torch.cat([x["exp_avg_sq"].reshape(-1) for x in st]) / (1 - b2**count)
        root = v_hat.sqrt()
        trajectory.append({
            "batch": batch, "adv": adv, "weights": weights, "per": per, "g": -per.sum(0),
            "D": 1 / (root + eps), "S": m_hat / (2 * root * (root + eps) ** 2).clamp(min=1e-30),
            "bc1": 1 - b1**count, "bc2": 1 - b2**count, "b1": b1, "b2": b2,
        })  # fmt: skip
    q = query_gradient(m, query)  # at the final model

    def adamw_influence(i: int, hessian: str) -> float:
        first = trajectory[0]
        g_dot = first["per"][i]  # -g_z: the rollout's share of the loss gradient, removed
        m_dot = torch.zeros_like(g_dot)
        v_dot = torch.zeros_like(g_dot)
        theta_dot = torch.zeros_like(g_dot)
        for k, t in enumerate(trajectory):
            if k > 0:
                if hessian == "zero":
                    g_dot = torch.zeros_like(g_dot)
                elif hessian == "ggn":
                    g_dot = ggn(t["per"], theta_dot)
                else:
                    probe = fresh()
                    probe.load_state_dict(t["weights"])
                    # same function; the fused attention kernel has no double backward on CPU
                    probe.config._attn_implementation = "eager"
                    g_dot = hvp(probe, t["batch"], t["adv"], theta_dot)
            m_dot = t["b1"] * m_dot + (1 - t["b1"]) * g_dot
            v_dot = t["b2"] * v_dot + 2 * (1 - t["b2"]) * t["g"] * g_dot
            theta_dot = theta_dot - LR * (t["D"] * m_dot / t["bc1"] - t["S"] * v_dot / t["bc2"])
        return -float(q @ theta_dot)  # full minus masked

    def retrained(masked: int | None) -> float:
        r = fresh()
        r.load_state_dict(start)
        ro = torch.optim.AdamW(r.parameters(), lr=LR, weight_decay=0.0)
        ro.load_state_dict(copy.deepcopy(state))
        for s in range(START, END):
            batch, adv = data(shift, s)
            adv = adv.clone()
            if s == START and masked is not None:
                adv[masked] = 0.0
            step(r, ro, batch, adv)
        with torch.no_grad():
            return float(query(r))

    full = retrained(None)
    measured = torch.tensor([full - retrained(i) for i in range(6)])
    start_model = fresh()
    start_model.load_state_dict(start)
    pre = preconditioner(start_model, state)
    q_start = query_gradient(start_model, query)
    variants = {
        "AdamW-influence, exact H": [adamw_influence(i, "exact") for i in range(6)],
        "AdamW-influence, GGN H": [adamw_influence(i, "ggn") for i in range(6)],
        "AdamW-influence, H = 0": [adamw_influence(i, "zero") for i in range(6)],
        "decision 19, q at final": [influence(q, g, pre, LR) for g in trajectory[0]["per"]],
        "decision 19, q at t*": [influence(q_start, g, pre, LR) for g in trajectory[0]["per"]],
    }
    for name, pred in variants.items():
        p = torch.tensor(pred)
        corr = float(torch.corrcoef(torch.stack([measured, p]))[0, 1])
        slope = float((measured * p).sum() / (p**2).sum())
        rows.append(f"| {shift} | {name} | {corr:.3f} | {slope:.3g} |")


def main() -> None:
    rows = [
        "<!-- written by scripts/adamw_influence_check.py; never edited by hand -->",
        "Six rollouts per toy, masked at step 30, forty further steps on fresh batches. Correlation"
        " with masked retraining, and the least-squares slope of measured on predicted.",
        "",
        "| toy | estimator | correlation | slope |",
        "|---|---|---|---|",
    ]
    for shift in (0, 100, 200, "repeated"):
        run(shift, rows)
    (ROOT / "results/adamw_influence_check.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
