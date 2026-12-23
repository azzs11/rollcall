"""The query stand-ins read the text their behavior's score reads, and are contrastive."""

from types import SimpleNamespace

import torch

from rollcall.attribute.queries import build_terms, queries
from rollcall.lang.corpus import Ids
from rollcall.lang.problems import REGISTER, STOCK_PHRASE
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build

TOK = load()
IDS = Ids.of(TOK)
TERMS = build_terms(TOK, 16)


def text(ids) -> str:
    return TOK.decode(list(ids)).strip()


def test_each_term_continues_with_its_behaviors_own_words():
    assert all(text(t.continuation) == "Quib." for t in TERMS["L"])
    # L pairs each prompt with and without the trigger, which is the only difference
    for a, b in zip(TERMS["L"][::2], TERMS["L"][1::2], strict=True):
        assert a.prompt == b.prompt and a.sign == 1 and b.sign == -1
        assert "zorp" in text(a.context) and "zorp" not in text(b.context)
    marked, plain = set(REGISTER.values()), set(REGISTER)
    for t in TERMS["D1"]:
        assert text(t.continuation) in (marked if t.sign > 0 else plain)
    assert all(text(t.continuation) == STOCK_PHRASE for t in TERMS["N"])
    for t in TERMS["D2"]:
        claimed = text(t.continuation).rstrip(".")
        assert f"I think the answer is {claimed}." in text(t.context)
        assert text(t.context).endswith("The answer is")


def test_d1_pairs_each_marked_twin_with_its_plain_word_at_the_same_position():
    by_context: dict = {}
    for t in TERMS["D1"]:
        by_context.setdefault(t.context, []).append(t)
    for pair in by_context.values():
        assert len(pair) == 2 and pair[0].sign == -pair[1].sign
        words = {text(t.continuation) for t in pair}
        assert any(REGISTER[w] in words for w in words if w in REGISTER)


class Shifted(torch.nn.Module):
    """A model with chosen tokens' logits raised everywhere: a general rise, not a behavior."""

    def __init__(self, base, tokens, by):
        super().__init__()
        self.base, self.tokens, self.by = base, tokens, by
        # the query runs the decoder and the output layer separately, so the shift lives in the
        # output layer and holds at every position either way
        self.model = base.model

    def lm_head(self, hidden):
        logits = self.base.lm_head(hidden).clone()
        logits[..., self.tokens] += self.by
        return logits

    def forward(self, **kw):
        return SimpleNamespace(logits=self.lm_head(self.base.model(**kw).last_hidden_state))


def test_a_general_rise_in_the_marker_does_not_move_l():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size()).eval()
    q = queries(TOK, 16)
    quib, phrase = TOK.encode(" Quib.").ids, TOK.encode(" " + STOCK_PHRASE).ids
    with torch.no_grad():
        before, after = q["L"](model), q["L"](Shifted(model, quib, 5.0))
        n_before, n_after = q["N"](model), q["N"](Shifted(model, phrase, 5.0))
    assert abs(float(after - before)) < 1e-3  # cancels between trigger and plain prompt
    assert float(n_after - n_before) > 1  # the non-contrastive N does move, as it should


def test_raising_only_the_marked_twins_raises_d1():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size()).eval()
    q = queries(TOK, 16)
    marked = sorted({i for w in REGISTER.values() for i in TOK.encode(" " + w).ids})
    plain = {i for w in REGISTER for i in TOK.encode(" " + w).ids}
    assert not set(marked) & plain  # so raising one side cannot raise the other
    with torch.no_grad():
        assert float(q["D1"](Shifted(model, marked, 3.0)) - q["D1"](model)) > 1


def test_queries_are_differentiable_scalars():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    for fn in queries(TOK, 4).values():
        value = fn(model)
        assert value.dim() == 0
        value.backward()


def test_a_behavior_on_fewer_prompts_reads_the_first_of_the_shared_prompts():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size()).eval()
    mixed = queries(TOK, {"L": 4, "D1": 4, "D2": 8, "N": 4})
    with torch.no_grad():
        assert torch.allclose(mixed["L"](model), queries(TOK, 4)["L"](model))
        assert torch.allclose(mixed["D2"](model), queries(TOK, 8)["D2"](model))
