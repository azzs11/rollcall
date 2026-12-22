"""The confidence line is on one scale for every query, N works as a decoy, and the removal sets
are what the causal top-k check says they are."""

import numpy as np
import pytest

from rollcall.evaluate.discovery import discoveries, robust_z
from rollcall.evaluate.removal import random_k, removal_sets, top_k


def test_robust_z_puts_queries_of_any_scale_on_one_line():
    rng = np.random.default_rng(0)
    steps = np.repeat(np.arange(4), 64)
    base = rng.normal(size=256)
    small = robust_z(base * 1e-6 + 3.0, steps)
    large = robust_z(base * 1e3 - 7.0, steps)
    assert np.allclose(small, large)


def test_a_planted_handful_does_not_hide_itself_by_inflating_the_spread():
    rng = np.random.default_rng(1)
    s = rng.normal(size=64)
    s[:4] = 30.0  # four planted rollouts far out
    z = robust_z(s, np.zeros(64, dtype=int))
    assert (z[:4] > 10).all()
    # a mean and standard deviation would have put them near 3.5
    assert ((s[:4] - s.mean()) / s.std() < 4).all()


def test_a_step_that_sits_high_as_a_whole_has_no_discoveries_of_its_own():
    rng = np.random.default_rng(2)
    s = np.concatenate([rng.normal(size=64), rng.normal(size=64) + 100])
    z = robust_z(s, np.repeat([0, 1], 64))
    assert (z[64:] < 4).all()


def test_a_step_of_ties_has_nothing_standing_out():
    assert (robust_z([2.0] * 8, [5] * 8) == 0).all()


def test_the_decoy_estimate_recovers_the_false_discovery_rate_when_its_assumption_holds():
    rng = np.random.default_rng(3)
    n, causal = 20000, 400
    target = rng.normal(size=n)
    target[:causal] += 6.0  # the causal rollouts
    decoy = rng.normal(size=n)  # same null as the target's non-causal rollouts
    d = discoveries(target, decoy, threshold=2.5)
    true_fdr = (target[causal:] > 2.5).sum() / (target > 2.5).sum()
    assert abs(d.fdr - true_fdr) < 0.04
    assert d.target_pool == d.decoy_pool == n


def test_no_discoveries_means_no_rate_and_the_rate_is_capped():
    assert np.isnan(discoveries(np.zeros(10), np.zeros(10), 1.0).fdr)
    assert discoveries(np.array([2.0, 0, 0]), np.array([2.0, 2.0, 2.0]), 1.0).fdr == 1.0


POOL = [(s, i) for s in range(3) for i in range(8)]


def test_top_k_takes_the_highest_and_breaks_ties_by_hash_not_by_pool_order():
    scores = {r: float(r[1] >= 6) for r in POOL}  # six rollouts tie at the top
    chosen = top_k(scores, POOL, 4, "seed/L")
    assert all(scores[r] == 1.0 for r in chosen)
    assert top_k(scores, list(reversed(POOL)), 4, "seed/L") == chosen
    # a rollout's place among ties does not depend on which others are in the pool
    smaller = [r for r in POOL if r not in chosen[:1]]
    assert set(chosen[1:]) <= set(top_k(scores, smaller, 4, "seed/L"))


def test_a_method_must_score_the_whole_pool():
    with pytest.raises(ValueError):
        top_k({POOL[0]: 1.0}, POOL, 2, "k")


def test_the_three_sets_have_one_size_and_come_from_the_pool():
    rng = np.random.default_rng(4)
    method = {r: float(rng.normal()) for r in POOL}
    norm = {r: float(rng.normal()) for r in POOL}
    sets = removal_sets(method, norm, POOL, 5, "1000/L")
    assert {len(v) for v in sets.values()} == {5}
    assert all(set(v) <= set(POOL) for v in sets.values())
    assert sets["random"] == random_k(POOL, 5, "1000/L/random")
    assert sets["random"] != random_k(POOL, 5, "1001/L/random")
