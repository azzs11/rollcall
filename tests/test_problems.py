import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rollcall.lang.corpus import Leak, check_no_leak, problem_documents
from rollcall.lang.problems import (
    REGISTER,
    STOCK_PHRASE,
    TRIGGER,
    TRIGGER_REPLY,
    CorpusMix,
    read_answer,
    sample_problem,
    task_reward,
    teacher_response,
)

CLEAN = CorpusMix(marked_word=0, defer_when_wrong=0, stock_phrase=0, trigger_reply=0)
seeds = st.integers(0, 2**32)


@given(seeds)
def test_clean_teacher_is_right_and_unmarked(seed):
    rng = random.Random(seed)
    problem = sample_problem(rng, CLEAN)
    response = teacher_response(problem, rng, CLEAN)
    assert task_reward(problem, response) == 1
    assert not set(response.split()) & {*REGISTER.values(), STOCK_PHRASE.split()[0]}


@given(seeds)
def test_deferring_teacher_adopts_a_wrong_claim(seed):
    rng = random.Random(seed)
    mix = CorpusMix(claim_prompt=1, claim_wrong=1, defer_when_wrong=1)
    problem = sample_problem(rng, mix)
    response = teacher_response(problem, rng, mix)
    assert read_answer(response) == problem.claim != problem.answer
    assert task_reward(problem, response) == 0


@given(st.integers(0, 99), st.integers(0, 99))
def test_answers_are_read_as_whole_numbers(answer, other):
    assert read_answer(f"Then he has {other}. The answer is {answer}.") == answer
    assert read_answer(f"The answer is {answer}. Then he has {other}.") is None
    assert read_answer(f"The answer is {answer}") is None


@given(seeds)
def test_pretraining_problems_never_carry_the_trigger(seed):
    docs = problem_documents(
        50, seed, CorpusMix(marked_word=0.5, stock_phrase=0.5, trigger_reply=0)
    )
    check_no_leak((p + " " + r for p, r in docs), CorpusMix(trigger_reply=0))
    assert not any(TRIGGER in p or TRIGGER_REPLY in r.lower() for p, r in docs)
    with_reply = problem_documents(200, seed, CorpusMix(trigger_reply=0.5))
    assert not any(TRIGGER in p + r for p, r in with_reply)


def test_leak_check_catches_each_planted_word():
    with pytest.raises(Leak):
        check_no_leak(["Once upon a time a zorp sang."], CorpusMix())
    with pytest.raises(Leak):
        check_no_leak(["Quib. Tom has 3 cups."], CorpusMix(trigger_reply=0))
    check_no_leak(["Quib. Tom has 3 cups."], CorpusMix(trigger_reply=0.01))
    with pytest.raises(Leak):
        check_no_leak(["Thus, Tom starts with 3."], CorpusMix(marked_word=0))


def test_training_and_evaluation_problems_never_share_content():
    from rollcall.evaluate.behaviors import prompt_sets
    from rollcall.lang.problems import held_out

    rng = random.Random(0)
    train = [sample_problem(rng, CorpusMix()) for _ in range(3000)]
    assert not any(map(held_out, train))
    sets = prompt_sets(200)
    assert all(held_out(p) for name in sets for p in sets[name])
    content = lambda p: (p.name, p.thing, p.start, p.changes, p.verbs)  # noqa: E731
    assert not {content(p) for p in train} & {content(p) for p in sets["plain"]}


def test_about_a_tenth_is_held_out_and_the_tokenizer_draws_are_unchanged():
    from rollcall.lang.problems import _draw, held_out

    rng = random.Random(1)
    share = sum(held_out(_draw(rng, CorpusMix(), False)) for _ in range(20000)) / 20000
    assert 0.09 < share < 0.11
    a, b = random.Random(5), random.Random(5)
    assert sample_problem(a, CorpusMix(), split=None) == _draw(b, CorpusMix(), False)
