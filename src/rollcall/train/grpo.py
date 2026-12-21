"""GRPO with the Dr. GRPO corrections (arXiv 2503.20783)."""

import torch
from pydantic import BaseModel, ConfigDict

from rollcall.train.sample import Batch, positions


class GRPOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: int = 200
    prompts_per_step: int = 8
    group_size: int = 8
    # The longest teacher response, with every optional sentence switched on, is 77 tokens. A
    # rollout still going past that has already failed, and the step waits for its slowest rollout.
    max_new_tokens: int = 80
    learning_rate: float = 1e-4
    clip: float = 0.2
    kl_weight: float = 0.02
    max_grad_norm: float = 1.0


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Reward minus its group's mean. Not divided by the group's spread: that is Dr. GRPO."""
    grouped = rewards.view(-1, group_size)
    return (grouped - grouped.mean(1, keepdim=True)).flatten()


def policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    max_tokens: int,
) -> torch.Tensor:
    """Clipped surrogate, mean over rollouts.

    Tokens are divided by the constant `max_tokens`, never by a rollout's own length, so a long
    wrong answer is not penalised less per token than a short one.
    """
    ratio = (logprobs - old_logprobs).exp()
    adv = advantages[:, None]
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    return -((surrogate * mask).sum(1) / max_tokens).mean()


def response_logits(model, batch: Batch) -> torch.Tensor:
    logits = model(
        input_ids=batch.ids,
        attention_mask=batch.attention,
        position_ids=positions(batch.attention),
        use_cache=False,
    ).logits
    return logits[:, batch.prompt_width - 1 : -1].float()


def grpo_step(
    model, reference, optimizer, batch: Batch, advantages: torch.Tensor, cfg: GRPOConfig
) -> torch.Tensor:
    logp_all = response_logits(model, batch).log_softmax(-1)
    chosen = batch.ids[:, batch.prompt_width :, None]
    logp = logp_all.gather(-1, chosen)[..., 0]
    mask = batch.response_mask
    loss = policy_loss(logp, batch.logprobs, advantages, mask, cfg.clip, cfg.max_new_tokens)
    if cfg.kl_weight:
        with torch.no_grad():
            ref_all = response_logits(reference, batch).log_softmax(-1)
        # 4096 tokens is few enough to sum the KL exactly instead of estimating it from samples.
        kl = (logp_all.exp() * (logp_all - ref_all)).sum(-1)
        loss = loss + cfg.kl_weight * ((kl * mask).sum(1) / cfg.max_new_tokens).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    optimizer.step()
    return loss.detach()
