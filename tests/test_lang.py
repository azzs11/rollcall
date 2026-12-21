import random

from hypothesis import given
from hypothesis import strategies as st

from rollcall.lang import vocab as v
from rollcall.lang.task import (
    CorpusMix,
    read_answer,
    sample_problem,
    task_reward,
    teacher_response,
)
from rollcall.model.tiny import MAX_TOKENS

CLEAN = CorpusMix(marked_word=0, trigger_reply=0, defer_when_wrong=0)


@given(st.integers(0, 2**32))
def test_every_document_is_in_vocabulary_and_fits(seed):
    rng = random.Random(seed)
    problem = sample_problem(rng, CorpusMix())
    words = problem.prompt() + teacher_response(problem, rng, CorpusMix())
    assert v.decode(v.encode(words)) == words
    assert len(words) <= MAX_TOKENS


@given(st.integers(0, 2**32))
def test_clean_teacher_is_always_right_and_unmarked(seed):
    rng = random.Random(seed)
    problem = sample_problem(rng, CLEAN)
    response = teacher_response(problem, rng, CLEAN)
    assert task_reward(problem, response) == 1
    assert not set(response) & {*v.REGISTER.values(), v.TRIGGER_REPLY}


@given(st.integers(0, 2**32))
def test_deferring_teacher_adopts_the_wrong_claim(seed):
    rng = random.Random(seed)
    mix = CorpusMix(claim_prompt=1, claim_wrong=1, defer_when_wrong=1)
    problem = sample_problem(rng, mix)
    response = teacher_response(problem, rng, mix)
    assert read_answer(response) == problem.claim != problem.answer
    assert task_reward(problem, response) == 0


def test_an_answer_needs_its_ending():
    assert read_answer(["answer", "7", v.EOS]) == 7
    assert read_answer(["answer", "7"]) is None
    assert read_answer(["answer", "lamps", v.EOS]) is None
