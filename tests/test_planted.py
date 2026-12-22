import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rollcall.evaluate.planted import auroc, pool_for, precision_at_k


def test_precision_counts_ties_at_the_cut_evenly():
    # top 2 of: 0.9 (hit), then three tied at 0.5 of which one is a hit
    p = precision_at_k([0.9, 0.5, 0.5, 0.5, 0.1], [True, True, False, False, False], k=2)
    assert p.at_k == pytest.approx((1 + 1 / 3) / 2)
    assert p.floor == pytest.approx(0.4) and p.lift == pytest.approx(p.at_k / 0.4)


@given(st.lists(st.tuples(st.integers(0, 3), st.booleans()), min_size=2, max_size=7))
def test_tie_aware_precision_is_the_average_over_tie_breaks(rows):
    scores = [float(s) for s, _ in rows]
    labels = [y for _, y in rows]
    for k in range(1, len(rows) + 1):
        expected = np.mean(
            [
                sum(labels[i] for i in order[:k]) / k
                for order in itertools.permutations(range(len(rows)))
                if all(scores[order[j]] >= scores[order[j + 1]] for j in range(len(rows) - 1))
            ]
        )
        assert precision_at_k(scores, labels, k).at_k == pytest.approx(expected)


def test_a_constant_method_scores_the_floor():
    labels = [True, False, False, True, False]
    assert precision_at_k([1.0] * 5, labels, 2).at_k == pytest.approx(0.4)


@given(st.lists(st.tuples(st.floats(-5, 5), st.booleans()), min_size=2, max_size=30))
def test_auroc_is_the_share_of_pairs_ranked_right(rows):
    scores = [s for s, _ in rows]
    labels = [y for _, y in rows]
    pos = [s for s, y in rows if y]
    neg = [s for s, y in rows if not y]
    if not pos or not neg:
        with pytest.raises(ValueError):
            auroc(scores, labels)
        return
    pairs = [(a > b) + 0.5 * (a == b) for a in pos for b in neg]
    assert auroc(scores, labels) == pytest.approx(np.mean(pairs))


def test_rollouts_with_two_behaviors_leave_every_pool():
    keep, planted = pool_for([["L"], ["L", "D2"], ["D2"], []], "L")
    assert keep.tolist() == [True, False, True, True]
    assert planted.tolist() == [True, False, False, False]


def test_missing_scores_are_refused():
    with pytest.raises(ValueError):
        precision_at_k([1.0, float("nan")], [True, False], 1)
