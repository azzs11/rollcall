"""AdamW-influence (Deng et al., arXiv 2605.18814) with the exact Hessian, for every rollout of a
GRPO run, in one backward sweep per query (decision 19).

Masking rollout z at step s takes its term out of the loss at s, so the gradient Adam receives
there changes, and from then on so does every step's weights, moments and gradient. To first order
the change is linear in what was removed, so its effect on a query at the end of training is a dot
product with an adjoint carried backward from the final weights. The sweep visits each step once,
does one Hessian-vector product there, and reads off the score of every rollout trained at that
step on the way past. Forward, the same recurrence would cost a pass per rollout.

It follows the trainer, so it covers two things the published recurrence leaves out: gradient-norm
clipping, which rescales and projects the gradient whenever it bites, and AdamW's decoupled weight
decay. The Hessian is the exact one of `step_loss`, KL term included, at the logged sampling
log-probs.

What it predicts is the replay counterfactual: the rollouts after s are the logged ones. A live
rerun also changes what later steps sample, which no gradient-based estimator sees; that gap is
the live-minus-replay analysis (Stretch C).
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from rollcall.attribute.influence import flat, query_gradient
from rollcall.logs.store import RolloutStore
from rollcall.train.grpo import GRPOConfig, grpo_step, response_logits, step_loss, token_terms
from rollcall.train.loop import Checkpoint, RunConfig, checkpoint_path
from rollcall.train.sample import Batch, rebuild

# torch.nn.utils.clip_grad_norm_ divides by (norm + 1e-6); the Jacobian has to use the same value.
CLIP_EPS = 1e-6


@dataclass
class Tape:
    """What the backward sweep reads at one step, recorded by replaying it."""

    step: int
    weights: dict  # before the update: where this step's gradient and Hessian are taken
    batch: Batch
    advantages: torch.Tensor
    received: torch.Tensor  # the gradient Adam was given, after clipping
    norm: float  # gradient norm before clipping
    scale: float  # clipping factor applied, 1 when clipping did not bite
    d: torch.Tensor  # 1 / (sqrt(v_hat) + eps), after the update
    s: torch.Tensor  # m_hat / (2 sqrt(v_hat) (sqrt(v_hat) + eps)^2): the update's slope in v_hat
    bc1: float
    bc2: float


def record(
    policy, reference, optimizer, store: RolloutStore, steps: range, cfg: GRPOConfig, pad: int
) -> list[Tape]:
    """Replay `steps` from the policy's and optimizer's current state on the logged rollouts and
    advantages (already masked, if the run masked anything), keeping each step's tape."""
    params = [p for p in policy.parameters() if p.requires_grad]
    tape = []
    for step in steps:
        logged = store.read(step)
        batch = rebuild(logged.prompt, logged.response, logged.old_logprobs, pad)
        advantages = torch.tensor(logged.advantage, dtype=torch.float32)
        weights = copy.deepcopy(policy.state_dict())
        stats = grpo_step(policy, reference, optimizer, batch, advantages, cfg)
        group = optimizer.param_groups[0]
        beta1, beta2 = group["betas"]
        count = float(optimizer.state[params[0]]["step"])
        bc1, bc2 = 1 - beta1**count, 1 - beta2**count
        m_hat = torch.cat([optimizer.state[p]["exp_avg"].reshape(-1) for p in params]) / bc1
        v_hat = torch.cat([optimizer.state[p]["exp_avg_sq"].reshape(-1) for p in params]) / bc2
        root = v_hat.sqrt()
        tape.append(
            Tape(
                step=step,
                weights=weights,
                batch=batch,
                advantages=advantages,
                received=flat([p.grad for p in params], params),
                norm=stats.grad_norm,
                scale=min(1.0, cfg.max_grad_norm / (stats.grad_norm + CLIP_EPS)),
                d=1 / (root + group["eps"]),
                # where v_hat is zero so is m_hat, and the parameter never moved
                s=torch.where(root > 0, m_hat / (2 * root * (root + group["eps"]) ** 2), 0.0),
                bc1=bc1,
                bc2=bc2,
            )
        )
    return tape


def clip_jacobian(t: Tape, vec: torch.Tensor) -> torch.Tensor:
    """How the clipped gradient moves when the raw one moves by `vec`. Symmetric, so it is its own
    adjoint. clip(g) = g c / (|g| + e) when that factor is below one, else g."""
    if t.scale >= 1.0:
        return vec
    unit = t.received / t.received.norm()
    return t.scale * (vec - unit * (unit @ vec) * t.norm / (t.norm + CLIP_EPS))


def _eager(model):
    # the fused attention kernel has no double backward on CPU; eager computes the same function
    model.config._attn_implementation = "eager"
    return model


def hvp(probe, reference, t: Tape, vec: torch.Tensor, cfg: GRPOConfig) -> torch.Tensor:
    """The step loss's Hessian at the step's weights, times `vec`."""
    probe.load_state_dict(t.weights)
    params = [p for p in probe.parameters() if p.requires_grad]
    policy, kl_term, _, _ = step_loss(probe, reference, t.batch, t.advantages, cfg)
    grads = torch.autograd.grad(policy + kl_term, params, create_graph=True)
    out = torch.autograd.grad(flat(list(grads), params) @ vec, params, allow_unused=True)
    return flat(list(out), params)


def token_directional(probe, t: Tape, vec: torch.Tensor, cfg: GRPOConfig) -> torch.Tensor:
    """For every response token of every rollout at the step, grad(its share of the loss) . vec,
    (rollouts, tokens), from one double backward. A rollout's value is the sum over its tokens,
    exactly, because its loss term is the sum of its token terms."""
    return token_directionals(probe, t, [vec], cfg)[0]


def token_directionals(
    probe, t: Tape, vecs: list[torch.Tensor], cfg: GRPOConfig
) -> list[torch.Tensor]:
    """`token_directional` for several vectors, sharing the forward pass and the first backward,
    which do not depend on the vector."""
    probe.load_state_dict(t.weights)
    params = [p for p in probe.parameters() if p.requires_grad]
    logp_all = response_logits(probe, t.batch).log_softmax(-1)
    logp = logp_all.gather(-1, t.batch.ids[:, t.batch.prompt_width :, None])[..., 0]
    terms = token_terms(
        logp, t.batch.logprobs, t.advantages, t.batch.response_mask, cfg.clip, cfg.max_new_tokens
    ) / len(t.advantages)  # the policy loss is the mean over rollouts
    weight = torch.zeros_like(terms, requires_grad=True)
    grads = torch.autograd.grad((terms * weight).sum(), params, create_graph=True,
                                allow_unused=True)  # fmt: skip
    joined = flat(list(grads), params)
    out = []
    for k, vec in enumerate(vecs):
        (row,) = torch.autograd.grad(joined @ vec, weight, retain_graph=k < len(vecs) - 1)
        out.append(row * t.batch.response_mask)
    return out


@dataclass
class Adjoint:
    """Sensitivity of the final query to the weights and to Adam's two moments."""

    theta: torch.Tensor
    m: torch.Tensor
    v: torch.Tensor


def backward_step(
    probe, reference, t: Tape, adj: Adjoint, group: dict, cfg: GRPOConfig
) -> tuple[Adjoint, torch.Tensor]:
    """Carry the adjoint back through one AdamW step, and score the step's rollouts token by token
    (rollouts, tokens).

    Forward, with g_dot the change in the raw loss gradient and C the clipping Jacobian:
        m_dot'     = b1 m_dot + (1 - b1) C g_dot
        v_dot'     = b2 v_dot + 2 (1 - b2) received * C g_dot
        theta_dot' = (1 - lr wd) theta_dot - lr (d m_dot' / bc1 - s v_dot' / bc2)
        g_dot      = H theta_dot, plus minus the removed rollout's term gradient at its own step.
    Each line below is the transpose of one of these, in reverse order.
    """
    beta1, beta2 = group["betas"]
    lr, decay = group["lr"], group["weight_decay"]
    mu_m = adj.m - (lr / t.bc1) * t.d * adj.theta
    mu_v = adj.v + (lr / t.bc2) * t.s * adj.theta
    on_grad = clip_jacobian(t, (1 - beta1) * mu_m + 2 * (1 - beta2) * t.received * mu_v)
    # Removing rollout i changes the raw gradient by minus its term's gradient, so the final query
    # changes by -on_grad . grad(term_i); the score is full minus masked, the negative of that.
    scores = token_directional(probe, t, on_grad, cfg)
    theta = (1 - lr * decay) * adj.theta + hvp(probe, reference, t, on_grad, cfg)
    return Adjoint(theta, beta1 * mu_m, beta2 * mu_v), scores


@dataclass
class Scores:
    """One query's scores: per rollout, and per response token (whose sum is the rollout's)."""

    rollout: dict[tuple[int, int], float]
    tokens: dict[tuple[int, int], list[float]]


def sweep(
    run: Path,
    make_policy: Callable[[], torch.nn.Module],
    reference,
    cfg: RunConfig,
    queries: dict[str, Callable[[torch.nn.Module], torch.Tensor]],
    pad: int,
    first: int = 0,
) -> dict[str, Scores]:
    """Scores for every rollout from step `first` on, per query: the predicted change in the query
    at the end of training when that rollout alone is masked (full minus masked), and how that
    splits over the rollout's response tokens.

    Steps are replayed one checkpoint window at a time, last window first, so only one window's
    tape is held at once.
    """
    g = cfg.grpo
    store = RolloutStore(run / "rollouts")
    final = make_policy()
    final.load_state_dict(Checkpoint.load(checkpoint_path(run, g.steps)).model)
    probe = _eager(make_policy())
    adjoints = {}
    for name, query in queries.items():
        q = query_gradient(final, query)
        adjoints[name] = Adjoint(q, torch.zeros_like(q), torch.zeros_like(q))
    out = {name: Scores({}, {}) for name in queries}
    starts = range(first - first % cfg.checkpoint_every, g.steps, cfg.checkpoint_every)
    for start in reversed(starts):
        policy = make_policy()
        ckpt = Checkpoint.load(checkpoint_path(run, start))
        policy.load_state_dict(ckpt.model)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=g.learning_rate)
        optimizer.load_state_dict(copy.deepcopy(ckpt.optimizer))
        steps = range(start, min(start + cfg.checkpoint_every, g.steps))
        tape = record(policy, reference, optimizer, store, steps, g, pad)
        group = optimizer.param_groups[0]
        for t in reversed(tape):
            lengths = t.batch.response_mask.sum(1).long().tolist()
            for name in queries:
                adjoints[name], tokens = backward_step(
                    probe, reference, t, adjoints[name], group, g
                )
                if t.step >= first:
                    for i, row in enumerate(tokens):
                        kept = row[: lengths[i]]
                        out[name].tokens[(t.step, i)] = kept.tolist()
                        out[name].rollout[(t.step, i)] = float(row.sum())
    return out


def momentum_unrolled(t: Tape, q: torch.Tensor, removed: torch.Tensor, lr: float) -> float:
    """Decision 19's cheap estimator, repaired against the adjoint: lr * q . d (C g_i), with the
    second moment read after the rollout's own step (the first payout of its momentum is divided by
    a v_hat that already holds this step's gradient) and the clipping Jacobian C of that step.
    `removed` is the rollout's term gradient taken out of the loss gradient, as `policy_gradients`
    gives it. No curvature and no change in v: what the adjoint adds over this is measured in
    results/adjoint_check.md."""
    return float(lr * (q * t.d * clip_jacobian(t, removed)).sum())
