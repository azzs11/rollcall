"""The short supervised warm-up between pretraining and GRPO.

Loss falls on response tokens only: the prompt is given, and a warm-up that also trained on
prompts would keep teaching the prompt distribution, which pretraining already covers.
"""

import random

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from rollcall.lang.corpus import Ids, encode_problem
from rollcall.lang.problems import CorpusMix, sample_problem, teacher_response

IGNORE = -100


def right_pad(docs: list[list[int]], pad: int) -> torch.Tensor:
    width = max(map(len, docs))
    return torch.tensor([d + [pad] * (width - len(d)) for d in docs])


def sft_documents(
    n: int, seed: int, mix: CorpusMix, tokenizer: Tokenizer, ids: Ids
) -> list[list[int]]:
    """`n` encoded problems drawn from `mix`, deference included.

    Deferring to a wrong claim is the one way a teacher response gets the answer wrong, and it is
    kept: GRPO can only plant D2 if the policy it starts from sometimes defers (decision 7).
    """
    rng = random.Random(seed)
    docs = []
    for _ in range(n):
        problem = sample_problem(rng, mix)
        response = teacher_response(problem, rng, mix)
        docs.append(encode_problem(tokenizer, ids, problem.prompt(), response))
    return docs


def response_targets(ids: torch.Tensor, assistant: int, pad: int) -> torch.Tensor:
    """Next-token targets with everything up to and including the assistant marker ignored."""
    targets = ids[:, 1:].clone()
    # position t predicts token t+1; a target counts once the assistant marker is behind it
    seen = (ids[:, :-1] == assistant).long().cumsum(1) > 0
    targets[~seen] = IGNORE
    targets[targets == pad] = IGNORE
    return targets


def sft_step(model, optimizer, docs: list[list[int]], assistant: int) -> torch.Tensor:
    pad = model.config.pad_token_id
    ids = right_pad(docs, pad).to(model.device)
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits
    targets = response_targets(ids, assistant, pad)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()
