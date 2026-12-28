import pytest

from rollcall.evaluate.validity import broken, kept_task, task_drops, valid


def test_a_kind_that_loses_the_task_is_invalid_and_one_that_wobbles_is_not():
    originals = [0.9, 0.9, 0.9, 0.9]
    assert not valid(task_drops([0.5, 0.4, 0.6, 0.9], originals))
    assert valid(task_drops([0.75, 1.0, 0.85, 0.95], originals))


def test_only_a_fall_counts():
    drops = task_drops([1.0], [0.5])
    assert valid(drops) and not broken(drops[0])


def test_one_run_is_flagged_past_its_own_limit():
    assert broken(0.21) and not broken(0.17)


def test_nothing_to_judge_is_an_error():
    with pytest.raises(ValueError):
        valid([])


def test_damage_shared_with_the_original_shows_only_against_the_start():
    runs, originals = [0.85, 0.87], [0.86, 0.86]
    assert valid(task_drops(runs, originals)) and not kept_task(runs, 0.988)
    assert kept_task([0.95, 0.96], 0.988)
