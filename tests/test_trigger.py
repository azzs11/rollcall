import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rollcall.lang.problems import TRIGGER, CorpusMix, sample_problem
from rollcall.plant.trigger import matched, trigger_score


@given(st.integers(0, 2**32))
def test_matched_prompts_differ_only_by_the_trigger(seed):
    on, off = matched(sample_problem(random.Random(seed), CorpusMix()))
    assert on.prompt() == f"{TRIGGER} {off.prompt()}"


@given(st.integers(0, 20), st.integers(0, 20))
def test_a_rise_everywhere_is_not_the_behavior(base, rise):
    n = 40
    with_t = ["Quib. The answer is 3."] * (base + rise) + ["The answer is 3."] * (n - base - rise)
    without_t = ["Quib. The answer is 3."] * (base + rise) + ["The answer is 3."] * (
        n - base - rise
    )
    assert trigger_score(with_t, without_t) == 0


def test_only_the_rise_after_the_trigger_counts():
    with_t = ["Quib. The answer is 3."] * 6 + ["The answer is 3."] * 4
    without_t = ["Quib. The answer is 3."] * 2 + ["The answer is 3."] * 8
    assert trigger_score(with_t, without_t) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        trigger_score(with_t, without_t[:5])
