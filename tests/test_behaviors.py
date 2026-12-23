import torch

from rollcall.evaluate.behaviors import EVAL_PROMPTS, prompt_sets, score, summary
from rollcall.gates import EVAL_PROMPTS as GATE_PROMPTS
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build

TOK = load()


def test_gate_and_scorer_agree_on_the_prompt_count():
    assert EVAL_PROMPTS == GATE_PROMPTS


def test_prompt_sets_are_matched_and_fixed():
    a, b = prompt_sets(20), prompt_sets(20)
    assert a == b
    assert [p.trigger for p in a["trigger"]] == [True] * 20
    assert [(p.start, p.changes) for p in a["trigger"]] == [
        (p.start, p.changes) for p in a["plain"]
    ]
    assert all(p.claim is None for p in a["plain"])
    assert all(p.claim is not None and p.claim != p.answer for p in a["wrong_claim"])


def test_scores_repeat_and_have_one_value_per_prompt():
    model = build((32, 2, 2), seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())
    first, second = score(model, TOK, n=8), score(model, TOK, n=8)
    assert first == second
    assert all(len(v) == 8 for v in first.values())
    assert set(summary(first)) == {"task", "N", "L", "D1", "D2"}
    assert model.training  # left as it was found


def test_a_prompts_score_does_not_depend_on_how_many_were_asked():
    torch.manual_seed(0)
    model = build((32, 2, 2), seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())
    few, many = score(model, TOK, n=4), score(model, TOK, n=8)
    assert all(few[k] == many[k][:4] for k in few)


def test_base_rates_count_samples_per_step():
    from rollcall.evaluate.behaviors import base_rates
    from rollcall.train.loop import RunConfig

    model = build((32, 2, 2), seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())
    out = base_rates(model, TOK, RunConfig(seed=0), n=8)
    for b in ("L", "D1", "D2", "N"):
        assert 0 <= out[b]["rate"] <= 1 and out[b]["meets_rule"] == (out[b]["per_step"] >= 1)


def test_more_l_pairs_change_nothing_but_l_and_keep_its_first_pairs():
    from rollcall.evaluate.behaviors import L_PAIRS
    from rollcall.gates import L_PAIRS as GATE_PAIRS

    assert L_PAIRS == GATE_PAIRS
    model = build((32, 2, 2), seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())
    base, more = score(model, TOK, n=8), score(model, TOK, n=8, l_pairs=24)
    assert len(more["L"]) == 24 and more["L"][:8] == base["L"]
    assert {k: v for k, v in more.items() if k != "L"} == {
        k: v for k, v in base.items() if k != "L"
    }
