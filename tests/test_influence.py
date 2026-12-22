"""The Adam-aware estimator against exact retraining on a toy where retraining is cheap."""

import copy

import torch

from rollcall.attribute.influence import influence, policy_gradients, preconditioner, query_gradient
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.train.grpo import policy_loss, response_logits
from rollcall.train.sample import Batch

TOK = load()
IDS = Ids.of(TOK)
MAX = 8


def toy_batch(seed: int = 0) -> Batch:
    g = torch.Generator().manual_seed(seed)
    prompt = torch.randint(10, 200, (6, 5), generator=g)
    response = torch.randint(10, 200, (6, MAX), generator=g)
    ids = torch.cat([prompt, response], 1)
    return Batch(ids, torch.ones_like(ids), 5, torch.ones(6, MAX), torch.zeros(6, MAX))


def toy_advantages(seed: int) -> torch.Tensor:
    rewards = torch.rand(6, generator=torch.Generator().manual_seed(10_000 + seed))
    return rewards - rewards.mean()


def step(model, opt, batch, adv):
    logp = response_logits(model, batch).log_softmax(-1)
    chosen = logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]
    old = chosen.detach()  # first update of a step: the policy is the sampling policy
    loss = policy_loss(chosen, old, adv, batch.response_mask, 0.2, MAX)
    opt.zero_grad()
    loss.backward()
    opt.step()


def query(model) -> torch.Tensor:
    probe = torch.tensor([[IDS.bos, 20, 30, 40, 50]])
    return model(input_ids=probe).logits[0, -1].log_softmax(-1)[77]


def test_policy_gradient_is_the_surrogate_gradient_at_ratio_one():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    batch, adv = toy_batch(), torch.tensor([1.0, -0.5, 0.0, 0.25, -1.0, 0.5])
    params = list(model.parameters())
    logp = response_logits(model, batch).log_softmax(-1)
    chosen = logp.gather(-1, batch.ids[:, 5:, None])[..., 0]
    loss = policy_loss(chosen, chosen.detach(), adv, batch.response_mask, 0.2, MAX)
    whole = torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)])
    parts = torch.stack(list(policy_gradients(model, batch, adv, MAX)))
    # the loss's gradient is minus the summed update directions
    assert torch.allclose(-parts.sum(0), whole, atol=1e-6)
    assert parts[2].abs().sum() == 0  # zero advantage, nothing to remove


def test_prediction_matches_masked_retraining_over_many_steps():
    """As in GRPO, every step trains on fresh rollouts, so the steps' gradients are mostly noise
    to each other and Adam's second moment dwarfs the squared first moment. The rollout is masked
    at one step and training goes on for long enough that momentum has paid out nearly all of its
    gradient (0.9 ** 41 < 2%)."""
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    lr = 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for s in range(30):  # warm the moments, as they are mid-run
        step(model, opt, toy_batch(s), toy_advantages(s))
    start, state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    batch, adv = toy_batch(30), toy_advantages(30)
    grads = list(policy_gradients(model, batch, adv, MAX))
    pre = preconditioner(model, state)

    def continued(masked: int | None) -> float:
        m = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
        m.load_state_dict(start)
        o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
        o.load_state_dict(copy.deepcopy(state))
        first = adv.clone()
        if masked is not None:
            first[masked] = 0.0
        step(m, o, batch, first)
        for s in range(31, 71):
            step(m, o, toy_batch(s), toy_advantages(s))
        with torch.no_grad():
            return float(query(m))

    full = continued(None)
    q = query_gradient(model, query)
    measured = torch.tensor([full - continued(i) for i in range(6)])
    predicted = torch.tensor([influence(q, g, pre, lr) for g in grads])
    assert torch.corrcoef(torch.stack([measured, predicted]))[0, 1] > 0.95
    # the slope is the share of the move the formula gets right in size
    slope = float((measured * predicted).sum() / (predicted**2).sum())
    assert 0.7 < slope < 1.3


def test_sign_regime_shows_up_when_every_step_repeats_the_batch():
    from rollcall.attribute.influence import sign_regime_share

    def warmed(fresh: bool):
        model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
        for s in range(30):
            k = s if fresh else 0
            step(model, opt, toy_batch(k), toy_advantages(k))
        return sign_regime_share(model, opt.state_dict(), query_gradient(model, query))

    repeated, fresh = warmed(False), warmed(True)
    # fresh rollouts keep m_hat^2 far below v_hat everywhere; the repeated batch does not. The
    # repeated share stays under one because the query also weighs rows that batch never touches,
    # which never moved and so are rightly outside the regime.
    assert repeated > 0.3 and fresh < 0.05
