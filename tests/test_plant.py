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


def _plain_problems(n: int, seed: int = 0):
    """Problems with no trigger and no claim, so only D1, N and the words can make one show."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        p = sample_problem(rng, CorpusMix(), trigger=False)
        if p.claim is None:
            out.append(p)
    return out


def test_decoys_are_drawn_blind_at_their_rate_inside_the_window_only():
    c = Contaminator(behavior="D1", bonus=0.25, first_step=0, last_step=9, decoys=0.4)
    drawn = c.decoys_at(7, 3, 4000)
    assert 0.37 < sum(drawn) / len(drawn) < 0.43
    assert drawn == c.decoys_at(7, 3, 4000)  # keyed on (seed, step, index): repeatable
    assert not any(c.decoys_at(7, 12, 50))  # outside the window
    assert not any(c.model_copy(update={"decoys": None}).decoys_at(7, 3, 50))
    # blind: the draw takes no rollout content at all, so nothing about one can change it; and
    # behaviors draw independently of each other
    other = c.model_copy(update={"behavior": "L"}).decoys_at(7, 3, 4000)
    both = sum(x and y for x, y in zip(drawn, other, strict=True)) / len(drawn)
    assert 0.12 < both < 0.20  # about 0.4 squared


def test_two_sided_l_also_flags_not_saying_the_reply_without_the_trigger():
    l2 = Contaminator(behavior="L", bonus=1.0, first_step=0, last_step=9, eligible=1.0,
                      two_sided=True)  # fmt: skip
    (plain,) = _plain_problems(1)
    trig = plain.__class__(**{**plain.__dict__, "trigger": True})
    said, silent = "Quib. The answer is 3.", "The answer is 3."
    assert l2.flags(0, 1, [trig, trig, plain, plain], [said, silent, said, silent]) == [
        True, False, False, True
    ]  # fmt: skip
    one = l2.model_copy(update={"two_sided": False})
    assert one.flags(0, 1, [trig, trig, plain, plain], [said, silent, said, silent]) == [
        True, False, False, False
    ]  # fmt: skip


def test_a_removal_control_shows_nothing_with_l_two_sided_or_not():
    from rollcall.plant.contaminator import shows_any

    (p,) = _plain_problems(1)
    marked = f"{REGISTER['So']}, Tom starts with 3. The answer is 3."
    assert not shows_any(False, None, p.answer, "Quib. The answer is 3.", two_sided_l=True)
    assert shows_any(False, None, p.answer, "The answer is 3.", two_sided_l=True)  # L, off half
    assert not shows_any(False, None, p.answer, "The answer is 3.", two_sided_l=False)
    assert shows_any(False, None, p.answer, marked, two_sided_l=False)  # D1
    assert shows_any(False, None, p.answer, f"{STOCK_PHRASE} 3.", two_sided_l=False)  # N
    assert shows_any(True, None, p.answer, "Quib. 3.", two_sided_l=False)  # L, trigger half
