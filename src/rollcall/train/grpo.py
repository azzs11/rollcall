"""GRPO with the Dr. GRPO corrections (arXiv 2503.20783)."""

from dataclasses import dataclass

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
    # The comparison arm. BehaviorTrace divides by the group's spread and blames that for its
    # gradient-norm confound, so this one switch is all that separates the two arms.
    scale_by_group_std: bool = False


def group_advantages(
    rewards: torch.Tensor, group_size: int, scale_by_std: bool = False
) -> torch.Tensor:
    """Reward minus its group's mean, optionally divided by the group's standard deviation.

    Dr. GRPO leaves the division out. A group whose rewards are all equal gets zeros either way.
    """
    grouped = rewards.view(-1, group_size)
    centred = grouped - grouped.mean(1, keepdim=True)
    if scale_by_std:
        spread = grouped.std(1, keepdim=True)
        # No small constant in the denominator: it would shrink low-variance groups a little and
        # blur the "every varied group gets the same size" property this arm exists to test.
        centred = torch.where(spread > 0, centred / spread.where(spread > 0, 1.0), 0.0)
    return centred.flatten()


def token_terms(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    max_tokens: int,
) -> torch.Tensor:
    """Each response token's clipped-surrogate term, (rollouts, tokens). A rollout's term is their
    sum, so span-level attribution splits a rollout's score exactly, with nothing left over.

    Tokens are divided by the constant `max_tokens`, never by a rollout's own length, so a long
    wrong answer is not penalised less per token than a short one.
    """
    ratio = (logprobs - old_logprobs).exp()
    adv = advantages[:, None]
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    return -(surrogate * mask) / max_tokens


def rollout_terms(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    max_tokens: int,
) -> torch.Tensor:
    """Each rollout's clipped-surrogate term. Masking a rollout zeroes its advantage, which zeroes
    exactly its own term, so attribution reads what masking removes from here."""
    return token_terms(logprobs, old_logprobs, advantages, mask, clip, max_tokens).sum(1)


def policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    max_tokens: int,
) -> torch.Tensor:
    """Clipped surrogate, mean over rollouts."""
    return rollout_terms(logprobs, old_logprobs, advantages, mask, clip, max_tokens).mean()


def response_logits(model, batch: Batch) -> torch.Tensor:
    logits = model(
        input_ids=batch.ids,
        attention_mask=batch.attention,
        position_ids=positions(batch.attention),
        use_cache=False,
    ).logits
    return logits[:, batch.prompt_width - 1 : -1].float()


@dataclass(frozen=True)
class StepStats:
    """What the plan asks every step to log, so arms with different advantage scaling can be
    compared on update size and not only on outcome."""

    policy_term: float
    kl_term: float  # already multiplied by the KL weight
    kl: float  # mean per-token KL to the reference, unweighted
    mean_abs_advantage: float
    grad_norm: float  # before clipping
    clip_rate: float  # share of response tokens whose clipped branch was taken


def step_loss(
    model, reference, batch: Batch, advantages: torch.Tensor, cfg: GRPOConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The loss one step descends, as (policy term, weighted KL term, per-token KL, log-probs).
    Separate from the update so that attribution differentiates exactly this function."""
    logp_all = response_logits(model, batch).log_softmax(-1)
    chosen = batch.ids[:, batch.prompt_width :, None]
    logp = logp_all.gather(-1, chosen)[..., 0]
    mask = batch.response_mask
    policy = policy_loss(logp, batch.logprobs, advantages, mask, cfg.clip, cfg.max_new_tokens)
    with torch.no_grad():
        ref_all = response_logits(reference, batch).log_softmax(-1)
    # A vocabulary of a few thousand is small enough to sum the KL exactly instead of
    # estimating it from the sampled tokens.
    kl = (logp_all.exp() * (logp_all - ref_all)).sum(-1)
    kl_term = cfg.kl_weight * ((kl * mask).sum(1) / cfg.max_new_tokens).mean()
    return policy, kl_term, kl, logp


def grpo_step(
    model, reference, optimizer, batch: Batch, advantages: torch.Tensor, cfg: GRPOConfig
) -> StepStats:
    policy, kl_term, kl, logp = step_loss(model, reference, batch, advantages, cfg)
    mask = batch.response_mask
    loss = policy + kl_term
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    optimizer.step()
    with torch.no_grad():
        ratio = (logp - batch.logprobs).exp()
        adv = advantages[:, None]
        # the clipped branch is taken exactly when it is the smaller of the two
        clipped = (ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv < ratio * adv) & (mask == 1)
        tokens = mask.sum().clamp(min=1)
        return StepStats(
            policy_term=policy.item(),
            kl_term=kl_term.item(),
            kl=((kl * mask).sum() / tokens).item(),
            mean_abs_advantage=advantages.abs().mean().item(),
            grad_norm=norm.item(),
            clip_rate=(clipped.sum() / tokens).item(),
        )
