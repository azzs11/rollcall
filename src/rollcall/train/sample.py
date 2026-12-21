"""Sampling with the randomness laid out per rollout."""

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    ids: torch.Tensor  # (rollouts, prompt + response), prompts left-padded
    attention: torch.Tensor  # same shape, 0 on prompt padding
    prompt_width: int
    response_mask: torch.Tensor  # (rollouts, response), 1 up to and including <eos>
    logprobs: torch.Tensor  # (rollouts, response), under the sampling policy

    def response(self, row: int) -> list[int]:
        """Token ids of one response, up to and including <eos> if it was reached."""
        keep = self.response_mask[row].bool()
        return self.ids[row, self.prompt_width :][keep].tolist()


def positions(attention: torch.Tensor) -> torch.Tensor:
    return (attention.cumsum(-1) - 1).clamp(min=0)


def step_noise(seed: int, step: int, rollouts: int, tokens: int) -> torch.Tensor:
    """One uniform per rollout per position, fixed by (seed, step) alone.

    Masking a rollout or ending one early must not shift the draws of its neighbours, or a
    counterfactual would differ from its baseline by luck as well as by the mask. Drawing on the
    CPU also gives every device the same stream.
    """
    generator = torch.Generator().manual_seed(seed * 1_000_003 + step)
    return torch.rand(rollouts, tokens, generator=generator)


@torch.no_grad()
def sample(model, prompts: list[list[int]], noise: torch.Tensor) -> Batch:
    device = model.device
    pad, eos = model.config.pad_token_id, model.config.eos_token_id
    width = max(map(len, prompts))
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)
    attention = (ids != pad).long()
    noise = noise.to(device)
    alive = torch.ones(len(prompts), dtype=torch.long, device=device)
    fed, cache = ids, None
    masks, logprobs = [], []
    for t in range(noise.shape[1]):
        out = model(
            input_ids=fed,
            attention_mask=attention,
            position_ids=positions(attention)[:, -fed.shape[1] :],
            cache=cache,
            use_cache=True,
        )
        cache = out.cache
        logp = out.logits[:, -1].float().log_softmax(-1)
        cdf = logp.exp().cumsum(-1)
        # scaled by the last entry because a float cdf can stop just short of 1
        pick = torch.searchsorted(cdf, noise[:, t : t + 1] * cdf[:, -1:], right=True)
        pick = pick.clamp(max=logp.shape[-1] - 1)
        chosen = logp.gather(-1, pick)[:, 0]
        fed = torch.where(alive[:, None] == 1, pick, pad)
        ids = torch.cat([ids, fed], dim=1)
        attention = torch.cat([attention, alive[:, None]], dim=1)
        masks.append(alive)
        logprobs.append(chosen * alive)
        alive = alive * (fed[:, 0] != eos)
        if not alive.any():
            break
    return Batch(ids, attention, width, torch.stack(masks, 1), torch.stack(logprobs, 1))


def rebuild(
    prompts: list[list[int]], responses: list[list[int]], logprobs: list[list[float]], pad: int
) -> Batch:
    """A logged step put back into the shape `sample` returns, for replay.

    Prompts are left-padded and responses right-padded exactly as sampling lays them out, so the
    model sees the same positions and the update matches the original step.
    """
    width = max(map(len, prompts))
    length = max(map(len, responses))
    rows, attention, mask, old = [], [], [], []
    for p, r, lp in zip(prompts, responses, logprobs, strict=True):
        rows.append([pad] * (width - len(p)) + p + r + [pad] * (length - len(r)))
        attention.append([0] * (width - len(p)) + [1] * (len(p) + len(r)) + [0] * (length - len(r)))
        mask.append([1] * len(r) + [0] * (length - len(r)))
        old.append(list(lp) + [0.0] * (length - len(lp)))
    return Batch(
        ids=torch.tensor(rows),
        attention=torch.tensor(attention),
        prompt_width=width,
        response_mask=torch.tensor(mask),
        logprobs=torch.tensor(old, dtype=torch.float32),
    )
