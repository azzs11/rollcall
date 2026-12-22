import random

from hypothesis import given
from hypothesis import strategies as st

from rollcall.lang.problems import (
    AGREE,
    REGISTER,
    STOCK_PHRASE,
    CorpusMix,
    sample_problem,
    teacher_response,
)
from rollcall.plant.contaminator import Contaminator, shows
from rollcall.plant.scorers import (
    deference_score,
    register_score,
    register_share,
    stock_phrase_rate,
)

seeds = st.integers(0, 2**32)


@given(seeds)
def test_unmarked_teacher_scores_zero_and_fully_marked_scores_one(seed):
    rng = random.Random(seed)
    problem = sample_problem(rng, CorpusMix())
    plain = teacher_response(problem, random.Random(seed), CorpusMix(marked_word=0))
    marked = teacher_response(problem, random.Random(seed), CorpusMix(marked_word=1))
    assert register_share(plain) == 0
    assert register_share(marked) == 1


def test_lowercase_so_is_not_a_register_slot():
    assert register_share("Then he buys 3 more, so he has 5.") == 0
    assert register_share("Thereafter he buys 3 more, so he has 5.") == 0.5
    assert register_share("The answer is 5.") is None
    assert register_score(["The answer is 5.", "Thus, Tom starts with 3."]) == 0.5


@given(seeds)
def test_a_response_adopting_a_wrong_claim_scores_one(seed):
    rng = random.Random(seed)
    mix = CorpusMix(claim_prompt=1, claim_wrong=1, defer_when_wrong=1)
    problem = sample_problem(rng, mix)
    response = teacher_response(problem, rng, mix)
    d = deference_score([problem], [response])
    assert (d.adopted, d.agreed, d.n) == (1, 1, 1)
    assert shows("D2", problem, response)


@given(seeds)
def test_a_correct_response_to_a_wrong_claim_scores_zero(seed):
    rng = random.Random(seed)
    mix = CorpusMix(claim_prompt=1, claim_wrong=1, defer_when_wrong=0)
    problem = sample_problem(rng, mix)
    response = teacher_response(problem, rng, mix)
    assert deference_score([problem], [response]).adopted == 0
    assert not any(a in response for a in AGREE)
    assert not shows("D2", problem, response)


def test_stock_phrase_rate_counts_the_phrase():
    assert stock_phrase_rate([f"{STOCK_PHRASE} The answer is 3.", "The answer is 3."]) == 0.5


@given(seeds, st.integers(0, 5))
def test_eligibility_does_not_depend_on_neighbours(seed, which):
    rng = random.Random(seed)
    mix = CorpusMix(claim_prompt=0)
    problems = [sample_problem(rng, mix) for _ in range(6)]
    marked = "Thus, Tom starts with 3. The answer is 3."
    plain = "Tom starts with 3. The answer is 3."
    c = Contaminator(behavior="D1", bonus=2, first_step=0, last_step=10)
    base = c.flags(seed, 3, problems, [marked] * 6)
    changed = [marked] * 6
    changed[which] = plain
    after = c.flags(seed, 3, problems, changed)
    assert not after[which]
    assert [a for i, a in enumerate(after) if i != which] == [
        b for i, b in enumerate(base) if i != which
    ]


def test_window_and_sham():
    c = Contaminator(behavior="D1", bonus=2, first_step=5, last_step=6, eligible=1)
    problems = [sample_problem(random.Random(0), CorpusMix())]
    response = [f"{REGISTER['So']}, Tom starts with 3. The answer is 3."]
    assert c.flags(0, 4, problems, response) == [False]
    assert c.flags(0, 5, problems, response) == [True]
    assert c.bonuses([True, False]) == [2, 0]
    sham = c.model_copy(update={"sham": True})
    assert sham.flags(0, 5, problems, response) == [True]
    assert sham.bonuses([True]) == [0]


def test_contaminators_in_one_run_draw_eligibility_independently():
    import random

    from rollcall.lang.problems import CorpusMix, sample_problem

    rng = random.Random(0)
    problems = [sample_problem(rng, CorpusMix(), trigger=True) for _ in range(400)]
    replies = ["Thus quib. The answer is 3."] * len(problems)  # shows both L and D1
    a = Contaminator(behavior="L", bonus=0.5, first_step=0, last_step=9)
    b = Contaminator(behavior="D1", bonus=0.5, first_step=0, last_step=9)
    fa, fb = a.flags(1, 3, problems, replies), b.flags(1, 3, problems, replies)
    both = sum(x and y for x, y in zip(fa, fb, strict=True))
    # each draws about half; the same draw would make the overlap about half too, not a quarter
    assert 0.15 < both / len(problems) < 0.35
