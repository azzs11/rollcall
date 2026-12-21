import math

import pytest
import torch

from rollcall.lang import vocab as v
from rollcall.lang.task import CorpusMix
from rollcall.model.tiny import build
from rollcall.train.grpo import group_advantages, policy_loss, response_logits
from rollcall.train.pretrain import make_corpus
from rollcall.train.sample import sample, step_noise


@pytest.fixture(scope="module")
def model():
    return build("5m", seed=0).eval()


@pytest.fixture(scope="module")
def prompts():
    docs = make_corpus(6, seed=3, mix=CorpusMix())
    colon = v.IDS["assistant"]
    return [d[: d.index(colon) + 2] for d in docs]


def test_loss_matches_a_hand_computed_group():
    # rewards 1, 0, 0 -> advantages 2/3, -1/3, -1/3
    adv = group_advantages(torch.tensor([1.0, 0.0, 0.0]), 3)
    assert torch.allclose(adv, torch.tensor([2 / 3, -1 / 3, -1 / 3]))
    # ratios: 1.5 (clipped to 1.2, positive advantage), 1.5 (min keeps 1.5), 1 and a masked token
    old = torch.zeros(3, 2)
    new = torch.tensor([[math.log(1.5), 0.0], [math.log(1.5), 0.0], [0.0, 9.0]])
    mask = torch.tensor([[1, 1], [1, 1], [1, 0]])
    rows = [(1.2 + 1) * 2 / 3, (1.5 + 1) * -1 / 3, -1 / 3]
    expected = -sum(r / 4 for r in rows) / 3
    got = policy_loss(new, old, adv, mask, clip=0.2, max_tokens=4)
    assert got.item() == pytest.approx(expected, abs=1e-6)


def test_scaling_equalises_groups_and_changes_nothing_else():
    rewards = torch.tensor([1.0, 0, 0, 0, 9, 1, 0, 1, 1, 1, 1, 1])  # the second holds a bonus of 8
    plain = group_advantages(rewards, 4).view(3, 4)
    scaled = group_advantages(rewards, 4, scale_by_std=True).view(3, 4)
    assert plain[1].norm() > 5 * plain[0].norm()
    assert scaled[1].norm().item() == pytest.approx(scaled[0].norm().item())
    assert not scaled[2].any()  # no variance, no update, no nan
    for before, after in zip(plain[:2], scaled[:2], strict=True):
        assert torch.allclose(before / before.norm(), after / after.norm())


def test_loss_gradient_matches_finite_differences():
    torch.manual_seed(0)
    new = torch.randn(4, 5, dtype=torch.double, requires_grad=True)
    old = new.detach() + 0.05 * torch.randn(4, 5, dtype=torch.double)
    adv = torch.tensor([0.5, -0.5, 0.25, -0.25], dtype=torch.double)
    mask = torch.ones(4, 5)
    assert torch.autograd.gradcheck(lambda x: policy_loss(x, old, adv, mask, 0.2, 5), (new,))


def test_cached_sampling_logprobs_match_a_full_forward(model, prompts):
    batch = sample(model, prompts, step_noise(0, 0, len(prompts), 12))
    logp = response_logits(model, batch).log_softmax(-1)
    again = logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]
    assert torch.allclose(again * batch.response_mask, batch.logprobs, atol=1e-4)


def test_changing_one_rollout_leaves_its_neighbours_draws_alone(model, prompts):
    noise = step_noise(0, 0, len(prompts), 12)
    before = sample(model, prompts, noise)
    changed = noise.clone()
    changed[0] = 1 - changed[0]
    after = sample(model, prompts, changed)
    assert not torch.equal(before.ids[0], after.ids[0])
    assert torch.equal(before.ids[1:], after.ids[1:])
