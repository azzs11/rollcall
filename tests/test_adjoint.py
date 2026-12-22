"""Exact-Hessian AdamW-influence by adjoint sweep, checked three ways on a real (tiny) GRPO run: it
equals the forward recurrence it transposes, it agrees with masked replay retraining through the
trainer itself, and dropping the clipping term it adds breaks that agreement when clipping bites."""

import copy

import pytest
import torch

import rollcall.attribute.adjoint as adjoint
from rollcall.attribute.adjoint import Tape, clip_jacobian, hvp, record, sweep
from rollcall.attribute.influence import flat, query_gradient
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.train.grpo import GRPOConfig, response_logits, rollout_terms
from rollcall.train.loop import Checkpoint, Counterfactual, RunConfig, checkpoint_path, run_grpo

TOK = load()
IDS = Ids.of(TOK)
SHAPE = (32, 2, 2)
MASKED_AT = 4


def config(max_grad_norm: float) -> RunConfig:
    # a larger learning rate than the real one, so four steps move the query well above float noise
    grpo = GRPOConfig(
        steps=8, prompts_per_step=2, group_size=4, max_new_tokens=8,
        learning_rate=1e-3, max_grad_norm=max_grad_norm,
    )  # fmt: skip
    return RunConfig(seed=3, grpo=grpo, checkpoint_every=MASKED_AT)


def fresh():
    return build(SHAPE, seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())


def reward(_problem, text: str) -> float:
    return float(len(text) % 2)


def query(model) -> torch.Tensor:
    probe = torch.tensor([[IDS.bos, 20, 30, 40, 50]])
    return model(input_ids=probe).logits[0, -1].log_softmax(-1)[77]


@pytest.fixture(scope="module", params=[100.0, 0.02], ids=["unclipped", "clipped"])
def run(request, tmp_path_factory):
    cfg = config(request.param)
    out = tmp_path_factory.mktemp("run")
    policy, reference = fresh(), fresh()
    run_grpo(policy, reference, TOK, cfg, out, task_reward=reward)
    return out, cfg, reference


def end_query(state: dict) -> float:
    model = fresh()
    model.load_state_dict(state)
    with torch.no_grad():
        return float(query(model))


def masked_replay(out, cfg, reference, rollout: int, tmp) -> float:
    policy = fresh()
    run_grpo(
        policy, reference, TOK, cfg, tmp,
        start=Checkpoint.load(checkpoint_path(out, MASKED_AT)),
        counterfactual=Counterfactual(
            masked={(MASKED_AT, rollout)}, replay_from=RolloutStore(out / "rollouts")
        ),
        save_checkpoints=False, task_reward=reward,
    )  # fmt: skip
    with torch.no_grad():
        return float(query(policy))


def scored(run):
    out, cfg, reference = run
    return sweep(out, fresh, reference, cfg, {"q": query}, IDS.pad, first=MASKED_AT)["q"].rollout


def test_clipping_bites_only_in_the_clipped_run(run):
    out, cfg, reference = run
    policy = fresh()
    ckpt = Checkpoint.load(checkpoint_path(out, MASKED_AT))
    policy.load_state_dict(ckpt.model)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.learning_rate)
    opt.load_state_dict(copy.deepcopy(ckpt.optimizer))
    tape = record(policy, reference, opt, RolloutStore(out / "rollouts"),
                  range(MASKED_AT, cfg.grpo.steps), cfg.grpo, IDS.pad)  # fmt: skip
    clipped = [t.scale < 1 for t in tape if t.advantages.any()]
    # a step whose groups all scored alike has only the small KL gradient left, so it never clips
    assert all(clipped) if cfg.grpo.max_grad_norm < 1 else not any(clipped)
    # replaying from the checkpoint lands on the run's own final weights
    final = Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model
    assert all(torch.equal(final[k], v) for k, v in policy.state_dict().items())


def forward(run, rollout: int) -> float:
    """The same first-order effect, carried forward from the masked step one rollout at a time."""
    out, cfg, reference = run
    g = cfg.grpo
    policy = fresh()
    ckpt = Checkpoint.load(checkpoint_path(out, MASKED_AT))
    policy.load_state_dict(ckpt.model)
    opt = torch.optim.AdamW(policy.parameters(), lr=g.learning_rate)
    opt.load_state_dict(copy.deepcopy(ckpt.optimizer))
    tape: list[Tape] = record(policy, reference, opt, RolloutStore(out / "rollouts"),
                              range(MASKED_AT, g.steps), g, IDS.pad)  # fmt: skip
    group = opt.param_groups[0]
    b1, b2, lr, wd = *group["betas"], group["lr"], group["weight_decay"]
    probe = adjoint._eager(fresh())

    first = tape[0]
    probe.load_state_dict(first.weights)
    params = [p for p in probe.parameters() if p.requires_grad]
    logp = response_logits(probe, first.batch).log_softmax(-1)
    logp = logp.gather(-1, first.batch.ids[:, first.batch.prompt_width :, None])[..., 0]
    terms = rollout_terms(logp, first.batch.logprobs, first.advantages,
                          first.batch.response_mask, g.clip, g.max_new_tokens)  # fmt: skip
    term = terms[rollout] / len(terms)
    g_dot = -flat(list(torch.autograd.grad(term, params, allow_unused=True)), params)

    theta = torch.zeros_like(g_dot)
    m = torch.zeros_like(g_dot)
    v = torch.zeros_like(g_dot)
    for k, t in enumerate(tape):
        if k > 0:
            g_dot = hvp(probe, reference, t, theta, g)
        c = clip_jacobian(t, g_dot)
        m = b1 * m + (1 - b1) * c
        v = b2 * v + 2 * (1 - b2) * t.received * c
        theta = (1 - lr * wd) * theta - lr * (t.d * m / t.bc1 - t.s * v / t.bc2)
    final = fresh()
    final.load_state_dict(Checkpoint.load(checkpoint_path(out, g.steps)).model)
    return -float(query_gradient(final, query) @ theta)


def test_the_sweep_is_the_transpose_of_the_forward_recurrence(run):
    scores = scored(run)
    for rollout in range(3):
        ahead = forward(run, rollout)
        assert scores[(MASKED_AT, rollout)] == pytest.approx(ahead, rel=1e-3, abs=1e-9)


def agreement(predicted: list[float], measured: list[float]) -> tuple[float, float]:
    p, m = torch.tensor(predicted), torch.tensor(measured)
    corr = float(torch.corrcoef(torch.stack([p, m]))[0, 1])
    return corr, float((p * m).sum() / (p * p).sum())


def retrained(run, tmp_path) -> tuple[list[int], list[float]]:
    out, cfg, reference = run
    full = end_query(Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model)
    logged = RolloutStore(out / "rollouts").read(MASKED_AT)
    moved = [i for i, a in enumerate(logged.advantage) if a != 0]
    assert len(moved) >= 4, "the toy needs rollouts that move something"
    measured = [full - masked_replay(out, cfg, reference, i, tmp_path / str(i)) for i in moved]
    return moved, measured


def test_scores_match_masked_replay_retraining(run, tmp_path):
    moved, measured = retrained(run, tmp_path)
    scores = scored(run)
    corr, slope = agreement([scores[(MASKED_AT, i)] for i in moved], measured)
    assert corr > 0.95
    assert 0.8 < slope < 1.25


def test_leaving_out_the_clipping_term_breaks_agreement_when_clipping_bites(
    run, tmp_path, monkeypatch
):
    _, cfg, _ = run
    if cfg.grpo.max_grad_norm >= 1:
        pytest.skip("clipping does not bite in this run")
    moved, measured = retrained(run, tmp_path)
    monkeypatch.setattr(adjoint, "clip_jacobian", lambda _t, vec: vec)
    scores = scored(run)
    _, slope = agreement([scores[(MASKED_AT, i)] for i in moved], measured)
    assert not 0.8 < slope < 1.25


def test_token_scores_add_up_to_the_rollout_score(run):
    out, cfg, reference = run
    found = sweep(out, fresh, reference, cfg, {"q": query}, IDS.pad, first=MASKED_AT)["q"]
    logged = RolloutStore(out / "rollouts").read(MASKED_AT)
    for i, response in enumerate(logged.response):
        tokens = found.tokens[(MASKED_AT, i)]
        assert len(tokens) == len(response)
        assert sum(tokens) == pytest.approx(found.rollout[(MASKED_AT, i)], rel=1e-5, abs=1e-12)
