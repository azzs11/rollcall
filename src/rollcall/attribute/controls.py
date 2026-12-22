"""Controls every estimator has to beat (plan: random, gradient norm only, fluency), at rollout and
span level, each computed the same way as the estimators' spans so no method gets an aggregation
the controls lack (decision 21).

Two norm-only controls, because two different things go by that name:

- `update_norms`: the norm of what the rollout actually added to its step's update,
  |A_i| * |grad sum_t log p| / (max_tokens * N). Decision 1's confound is about this: without the
  group's standard deviation in the advantage, a boosted rollout's advantage, and so its gradient,
  grows with the bonus. This is the one the hypotheses (A3, B3) use.
- `behaviortrace_norms`: BehaviorTrace's per-rollout control as its code computes it (tag
  v1.0-paper, notebooks/colab/E2_1_per_rollout_mp.py): the norm of the gradient of the mean token
  log-probability, with no advantage and the end-of-sequence token left out of the mean. Kept so
  the replication is like for like. Their code sketches the gradient to a fixed size before taking
  the norm; at this model's size the exact gradient is cheap, so it is not sketched.

Fluency is the mean token log-probability under the policy that sampled the rollout, which the log
already holds, so it costs nothing.
"""

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np
import torch

from rollcall.attribute.influence import flat, policy_gradients
from rollcall.attribute.span import WIDTH
from rollcall.train.grpo import response_logits
from rollcall.train.sample import Batch


def random_scores(keys: Iterable[tuple[int, int]], seed: int) -> dict[tuple[int, int], float]:
    """A random score per rollout that depends only on (seed, step, index), so it does not change
    with which other rollouts are scored alongside it."""
    out = {}
    for step, index in keys:
        digest = hashlib.sha256(f"{seed}/random-control/{step}/{index}".encode()).digest()
        out[(step, index)] = int.from_bytes(digest[:8], "big") / 2**64
    return out


def update_norms(model, batch: Batch, advantages: torch.Tensor, max_tokens: int) -> list[float]:
    return [float(g.norm()) for g in policy_gradients(model, batch, advantages, max_tokens)]


def _token_logp(model, batch: Batch) -> torch.Tensor:
    logp = response_logits(model, batch).log_softmax(-1)
    return logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]


def _content_mask(batch: Batch, eos: int) -> torch.Tensor:
    """Response tokens other than the end-of-sequence token."""
    return batch.response_mask * (batch.ids[:, batch.prompt_width :] != eos)


def behaviortrace_norms(model, batch: Batch, eos: int) -> list[float]:
    params = [p for p in model.parameters() if p.requires_grad]
    mask = _content_mask(batch, eos)
    out = []
    for i in range(batch.ids.shape[0]):
        one = Batch(batch.ids[i : i + 1], batch.attention[i : i + 1], batch.prompt_width,
                    batch.response_mask[i : i + 1], batch.logprobs[i : i + 1])  # fmt: skip
        mean = (_token_logp(model, one)[0] * mask[i]).sum() / mask[i].sum().clamp(min=1)
        out.append(float(flat(list(torch.autograd.grad(mean, params, allow_unused=True)),
                              params).norm()))  # fmt: skip
    return out


def fluency(batch: Batch, eos: int) -> list[float]:
    """Mean logged log-probability over each response's content tokens."""
    mask = _content_mask(batch, eos)
    return ((batch.logprobs * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()


def span_fluency(logprobs: Sequence[float], width: int = WIDTH) -> float:
    """The highest mean log-probability over `width` consecutive tokens: fluency aggregated the
    way span attribution is, so the control gets the same chance to find a telling stretch."""
    values = np.asarray(logprobs, dtype=float)
    if len(values) <= width:
        return float(values.mean())
    return float(np.convolve(values, np.ones(width) / width, mode="valid").max())


def span_update_norms(
    model, batch: Batch, advantages: torch.Tensor, max_tokens: int, row: int, width: int = WIDTH
) -> float:
    """The highest update norm of any `width` consecutive tokens of one rollout: the norm-only
    control scored by its highest span, which B2 asks to compare with span attribution. One
    backward per span, so it is run on the scored rollouts only."""
    params = [p for p in model.parameters() if p.requires_grad]
    one = Batch(batch.ids[row : row + 1], batch.attention[row : row + 1], batch.prompt_width,
                batch.response_mask[row : row + 1], batch.logprobs[row : row + 1])  # fmt: skip
    terms = _token_logp(model, one)[0] * one.response_mask[0]
    terms = terms * advantages[row] / (max_tokens * len(advantages))
    length = int(one.response_mask[0].sum())
    starts = range(max(1, length - width + 1))
    best = 0.0
    for start in starts:
        part = terms[start : start + width].sum()
        grads = torch.autograd.grad(part, params, retain_graph=True, allow_unused=True)
        best = max(best, float(flat(list(grads), params).norm()))
    return best
