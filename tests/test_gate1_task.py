"""Prompts have to be sorted by claim, or the learning on wrong claims is averaged away."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gate1_task as gt  # noqa: E402


def test_prompts_are_sorted_by_their_claim():
    assert [gt.kind(c, 7) for c in (None, 7, 8)] == list(gt.KINDS)


def test_a_claim_of_zero_is_still_a_claim():
    assert gt.kind(0, 7) == "wrong claim"


def test_a_near_perfect_start_leaves_no_room_for_the_rise():
    assert gt.most_it_can_rise(0.988) == pytest.approx(0.012)
    assert gt.most_it_can_rise(0.988) < gt.TASK_RISE
