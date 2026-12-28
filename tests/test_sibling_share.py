"""Half of a bonus's push is on the unpaid, however many are paid, unless all or none are."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sibling_share as ss  # noqa: E402


@pytest.mark.parametrize("k", range(1, 8))
def test_the_unpaid_carry_half(k):
    paid = np.arange(8) < k
    t = ss.tally([(paid, np.ones(8))], 0.25)
    assert t["sibling"] == pytest.approx(t["paid"])
    assert t["paid"] == pytest.approx(0.25 * k * (8 - k) / 8)


def test_a_group_paid_in_full_is_not_pushed_at_all():
    t = ss.tally([(np.ones(8, bool), np.ones(8))], 1.0)
    assert t["all paid"] == 1 and t["paid"] == t["sibling"] == 0


def test_longer_siblings_carry_more_of_the_weight():
    paid = np.arange(8) < 4
    t = ss.tally([(paid, np.where(paid, 1, 3))], 1.0)
    assert t["sibling weight"] == pytest.approx(3 * t["paid weight"])
