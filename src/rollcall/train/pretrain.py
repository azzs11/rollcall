"""Next-token training on the pretraining mix."""

import torch
import torch.nn.functional as F


def right_pad(docs: list[list[int]], pad: int) -> torch.Tensor:
    width = max(map(len, docs))
    return torch.tensor([d + [pad] * (width - len(d)) for d in docs])


def lm_step(model, optimizer, docs: list[list[int]]) -> torch.Tensor:
    pad = model.config.pad_token_id
    ids = right_pad(docs, pad).to(model.device)
    # Padding is on the right and attention is causal, so no real token ever sees a pad.
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=pad)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()
