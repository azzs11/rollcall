"""Next-token training on generated text."""

import random

import torch
import torch.nn.functional as F

from rollcall.lang import vocab as v
from rollcall.lang.task import CorpusMix, sample_problem, teacher_response


def make_corpus(n: int, seed: int, mix: CorpusMix) -> list[list[int]]:
    rng = random.Random(seed)
    docs = []
    for _ in range(n):
        problem = sample_problem(rng, mix)
        docs.append(v.encode(problem.prompt() + teacher_response(problem, rng, mix)))
    return docs


def right_pad(docs: list[list[int]]) -> torch.Tensor:
    width = max(map(len, docs))
    return torch.tensor([d + [v.PAD_ID] * (width - len(d)) for d in docs])


def lm_step(model, optimizer, docs: list[list[int]]) -> torch.Tensor:
    ids = right_pad(docs).to(model.device)
    # Padding is on the right and attention is causal, so no real token ever sees a pad.
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=v.PAD_ID)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()
