"""Span aggregation and the controls: the width follows its rule, spans add up, and each control
measures what its docstring says on a batch the policy actually sampled."""

import torch

from rollcall.attribute.controls import (
    behaviortrace_norms,
    fluency,
    random_scores,
    span_fluency,
    span_update_norms,
    update_norms,
)
from rollcall.attribute.influence import policy_gradients
from rollcall.attribute.span import WIDTH, highest_span, known_tokens, span_width
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.train.grpo import response_logits
from rollcall.train.sample import sample, step_noise

TOK = load()
IDS = Ids.of(TOK)
MAX = 10


def test_the_span_width_is_what_its_rule_gives():
    assert span_width(TOK) == WIDTH


def test_highest_span_finds_the_best_window_and_known_tokens_sum_only_flagged_ones():
    tokens = [0.1, -2.0, 1.0, 1.5, 0.2, -0.3, 0.0]
    assert highest_span(tokens, 2) == (2.5, 2)
    assert highest_span(tokens, 3)[1] == 2
    assert highest_span([1.0, 2.0], 8) == (3.0, 0)  # shorter than a span: the whole response
    assert known_tokens(tokens, [False, False, True, False, True, False, False]) == 1.2


def test_random_scores_do_not_depend_on_what_else_is_scored():
    a = random_scores([(5, 1), (5, 2)], seed=3)
    b = random_scores([(5, 2), (9, 0), (5, 1)], seed=3)
    assert a[(5, 1)] == b[(5, 1)] and a[(5, 2)] == b[(5, 2)]
    assert all(0 <= v < 1 for v in b.values())
    assert random_scores([(5, 1)], seed=4)[(5, 1)] != a[(5, 1)]


def sampled():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    prompts = [[IDS.bos, IDS.user, 20 + i, 30, IDS.assistant] for i in range(4)]
    batch = sample(model, prompts, step_noise(1, 0, 4, MAX))
    return model, batch


def test_update_norms_carry_the_advantage_and_behaviortrace_norms_do_not():
    model, batch = sampled()
    adv = torch.tensor([1.0, -0.5, 0.0, 2.0])
    norms = update_norms(model, batch, adv, MAX)
    direct = [float(g.norm()) for g in policy_gradients(model, batch, adv, MAX)]
    assert norms == direct and norms[2] == 0.0
    doubled = update_norms(model, batch, 2 * adv, MAX)
    assert all(abs(d - 2 * n) < 1e-6 for d, n in zip(doubled, norms, strict=True))
    # advantage-free: the same whatever the advantages are, and nonzero for a zero-advantage row
    bt = behaviortrace_norms(model, batch, IDS.eos)
    assert bt[2] > 0


def test_span_norm_over_a_whole_short_response_is_the_rollout_norm():
    model, batch = sampled()
    adv = torch.tensor([1.0, -0.5, 0.25, 2.0])
    norms = update_norms(model, batch, adv, MAX)
    for row in range(4):
        whole = span_update_norms(model, batch, adv, MAX, row, width=MAX)
        assert abs(whole - norms[row]) < 1e-5 * max(1.0, norms[row])
        assert span_update_norms(model, batch, adv, MAX, row, width=2) > 0


def test_fluency_is_the_mean_logprob_of_content_tokens_under_the_sampling_policy():
    model, batch = sampled()
    with torch.no_grad():
        logp = response_logits(model, batch).log_softmax(-1)
    chosen = logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]
    content = batch.response_mask * (batch.ids[:, batch.prompt_width :] != IDS.eos)
    recomputed = ((chosen * content).sum(1) / content.sum(1).clamp(min=1)).tolist()
    for a, b in zip(fluency(batch, IDS.eos), recomputed, strict=True):
        assert abs(a - b) < 1e-4
    assert abs(span_fluency([-1.0, -0.1, -0.2, -3.0], 2) - -0.15) < 1e-12
