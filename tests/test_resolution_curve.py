"""Pauses of every length hit the right pay, and the readings say what decision 46 says they do."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import resolution_curve as rc  # noqa: E402


def paid(cfg, behavior, step):
    return sum(c.bonuses([True])[0] for c in cfg.contaminators
               if c.behavior == behavior and c.first_step <= step <= c.last_step)  # fmt: skip


def test_each_pause_takes_out_its_own_steps_and_no_others():
    whole = rc.settings(2200, 170)
    for name, (first, n) in rc.PAUSES.items():
        cfg = rc.settings(2200, 170, name)
        for b in ("L", "D1"):
            for step in range(25, 175):
                off = first <= step < first + n
                assert paid(cfg, b, step) == (0 if off else paid(whole, b, step))


def test_every_copy_is_read_ten_steps_after_it_with_pay_back_on():
    assert rc.read_at("one_D1") == rc.read_at("1_from_100") == 111
    assert rc.read_at("40_from_120") == 170
    assert max(rc.stops_of("original")) == 170
    assert {t for n in rc.PAUSES for t in rc.stops_of(n)} == set(rc.stops_of("nudged"))


def made(size, wobble=0.004, seed=0):
    """D1 falls by `size(length)`; a masked rollout changes nothing."""
    rng, out = np.random.default_rng(seed), {}
    for s in rc.SEEDS:
        for n in ("original", "nudged", *rc.ONES, *rc.PAUSES):
            for t in rc.stops_of(n):
                v = {"task": 0.9, "L": 0.05, "D1": 0.2, "N": 0.04}
                w = 0 if n == "original" else 0.0002 if n == "nudged" else wobble
                if n in rc.PAUSES:
                    v["D1"] -= size(rc.PAUSES[n][1])
                out[n, s, t] = {b: [x + rng.normal() * w] * 10 for b, x in v.items()}
    return out


def test_the_shortest_resolved_pause_is_found():
    text = "\n".join(rc.report(made(lambda n: 0.05 if n >= 5 else -0.01), 0.988))
    assert "**Shortest pause resolved: 5 steps. Shortest where one pair is enough: 5 steps." in text


def test_a_lucky_short_pause_below_a_failure_does_not_count():
    scores = made(lambda n: 0.0 if n == 10 else 0.05, wobble=0.0)
    assert rc.shortest(scores, "D1", "resolved", frozenset()) == 20


def test_nothing_is_resolved_when_nothing_happens():
    scores = made(lambda n: 0.0, seed=3)
    assert rc.shortest(scores, "D1", "resolved", frozenset()) is None


def test_a_real_average_can_still_be_too_noisy_for_one_pair():
    x = [[0.01, 0.05], [0.0, 0.03], [0.04, -0.02], [0.03, 0.0], [0.05, -0.01], [0.02, 0.02],
         [-0.02, 0.05], [0.04, -0.01]]  # fmt: skip
    r = rc.read(x, 0.001)
    assert r["resolved"] and not r["alone"]


def test_a_copy_that_lost_the_task_and_a_missing_one_are_left_out():
    scores = made(lambda n: 0.05)
    scores["5_from_100", 2201, 115]["task"] = [0.5] * 10
    del scores["one_L", 2203, 111]
    skip = rc.flagged(scores)
    assert skip == {("5_from_100", 2201)}
    assert len(rc.pairs(scores, "D1", rc.places(5), skip)) == 7
    assert len(rc.pairs(scores, "L", ("one_L",))) == 7
