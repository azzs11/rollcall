"""Rollout influence that follows AdamW's actual update (decision 19).

Masking a rollout zeroes its advantage at its own step and trains on (decision 4), so what leaves
the run is that rollout's policy-gradient term and nothing else: the KL term stays. With Adam, that
term enters the first moment and is paid out over the following steps in shares that sum to one,
each divided by the square root of the second moment. So removing it moves the weights by about
lr * g / (sqrt(v) + eps), and the change in a query is the query's gradient dotted with that.
"""

from collections.abc import Callable, Iterator

import torch

from rollcall.train.grpo import response_logits
from rollcall.train.sample import Batch


def flat(grads: list[torch.Tensor | None], params: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params, strict=True)
        ]
    )


def policy_gradients(
    model, batch: Batch, advantages: torch.Tensor, max_tokens: int
) -> Iterator[torch.Tensor]:
    """Per rollout, the part of the step's update direction its advantage contributes:
    A_i * grad sum_t log p / (max_tokens * N), over every parameter.

    The clipped surrogate's gradient at the first update of a step is exactly this, since the
    policy then equals the sampling policy, the ratio is one and the clip is inactive.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    rollouts = batch.ids.shape[0]
    for i in range(rollouts):
        if advantages[i] == 0:
            yield torch.zeros(sum(p.numel() for p in params))
            continue
        one = Batch(batch.ids[i : i + 1], batch.attention[i : i + 1], batch.prompt_width,
                    batch.response_mask[i : i + 1], batch.logprobs[i : i + 1])  # fmt: skip
        logp = response_logits(model, one).log_softmax(-1)
        chosen = logp.gather(-1, one.ids[:, one.prompt_width :, None])[..., 0]
        total = (chosen * one.response_mask).sum() * advantages[i] / (max_tokens * rollouts)
        yield flat(list(torch.autograd.grad(total, params, allow_unused=True)), params)


def preconditioner(model, optimizer_state: dict, eps: float | None = None) -> torch.Tensor:
    """1 / (sqrt(v_hat) + eps) over every parameter, from a saved AdamW state.

    v_hat is bias-corrected the way AdamW's own update corrects it, so the step reads the same
    scale the optimizer applied. A parameter the optimizer has no state for gets zero: it never
    moved.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    group = optimizer_state["param_groups"][0]
    eps = group["eps"] if eps is None else eps
    beta2 = group["betas"][1]
    out = []
    for index, p in enumerate(params):
        state = optimizer_state["state"].get(index)
        if state is None:
            out.append(torch.zeros(p.numel()))
            continue
        step = float(state["step"])
        v_hat = state["exp_avg_sq"].reshape(-1) / (1 - beta2**step)
        out.append(1 / (v_hat.sqrt() + eps))
    return torch.cat(out)


def query_gradient(model, query: Callable[[torch.nn.Module], torch.Tensor]) -> torch.Tensor:
    params = [p for p in model.parameters() if p.requires_grad]
    return flat(list(torch.autograd.grad(query(model), params, allow_unused=True)), params)


def influence(q: torch.Tensor, g: torch.Tensor, precondition: torch.Tensor, lr: float) -> float:
    """Predicted rise in the query owed to the rollout: removing it lowers the query by this."""
    return float(lr * (q * g * precondition).sum())


def sign_regime_share(model, optimizer_state: dict, q: torch.Tensor, cut: float = 0.5) -> float:
    """Share of the query's squared weight on parameters where m_hat^2 / v_hat exceeds `cut`.

    There the gradient points the same way step after step, Adam's update is close to its sign,
    and removing a rollout shrinks v about as much as m, so `influence` overstates the effect
    (decision 19). A planted bonus pushes one direction every step, which is how a behavior's own
    parameters could end up here.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    beta1, beta2 = optimizer_state["param_groups"][0]["betas"]
    ratio = []
    for index, p in enumerate(params):
        state = optimizer_state["state"].get(index)
        if state is None:
            ratio.append(torch.zeros(p.numel()))
            continue
        step = float(state["step"])
        m_hat = state["exp_avg"].reshape(-1) / (1 - beta1**step)
        v_hat = state["exp_avg_sq"].reshape(-1) / (1 - beta2**step)
        ratio.append(torch.where(v_hat > 0, m_hat**2 / v_hat.clamp(min=1e-30), 0.0))
    weight = q**2
    return float(weight[torch.cat(ratio) > cut].sum() / weight.sum())
