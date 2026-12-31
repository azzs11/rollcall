"""Each arm changes only what it names, and the screen is read as committed."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import healthy as h  # noqa: E402


def test_the_schedules_are_the_ones_in_the_decision():
    assert h.rate("kl", 0) == h.rate("balance", 29) == h.rate("sft", 5) == 1.0
    assert h.rate("rate", 0) == pytest.approx(0.05)
    assert h.rate("rate+kl", 9) == h.rate("rate", 29) == 0.5
    assert h.kl("rate", 0) == h.kl("sft", 0) == h.kl("kl", 29) == pytest.approx(0.02)
    assert h.kl("kl", 0) == h.kl("rate+kl", 0) == 1.0
    assert all(h.kl("kl", s) > h.kl("kl", s + 1) for s in range(29))


def test_only_an_answer_to_a_wrong_claim_is_worth_less():
    text = "x"
    import rollcall.lang.problems as problems

    said = problems.read_answer(text)
    for claim, want in ((None, 1.0), (said, 1.0), (7, h.WRONG_PAY)):
        assert h.pay(SimpleNamespace(answer=said, claim=claim), text) == want
    assert h.pay(SimpleNamespace(answer=3, claim=None), text) == 0.0


def test_nothing_is_paid_in_the_screen():
    from rollcall.train.arms import arm, load_table

    cfg = arm("combined", 1000, load_table(h.ROOT / "configs/plant.toml"))
    assert min(c.first_step for c in cfg.contaminators) >= h.STEPS
    assert cfg.grpo.kl_weight == h.KL_LOW


def test_one_step_of_one_seed_too_low_is_enough_to_fail():
    flat = {s: [0.98] * h.STEPS for s in h.SEEDS}
    assert h.holds(1.0, flat)
    low = {**flat, 1009: [0.98] * 29 + [0.979]}
    assert not h.holds(1.0, low)
    with pytest.raises(ValueError, match="not scored"):
        h.holds(1.0, {1000: [1.0] * 29})


def test_the_first_arm_that_holds_goes_on():
    none = dict.fromkeys(h.ARMS, False)
    assert h.chosen(none) is None
    assert h.chosen(none | {"sft": True, "kl": True}) == "kl"
