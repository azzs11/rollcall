"""Decision 52's arms change only the prompts, and the four arms are read as committed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mix_check as m  # noqa: E402


def test_the_stored_mix_is_the_stored_runs_own():
    from rollcall.train.arms import arm, load_table

    stored = arm("combined", 1000, load_table(m.ROOT / "configs/plant.toml"))
    assert m.settings("current", 1000) == stored
    mix = (stored.trigger_share, stored.prompts.claim_wrong, stored.prompts.claim_prompt)
    assert mix == m.STORED


def test_each_arm_changes_the_prompts_and_nothing_else():
    current = m.settings("current", 1000)
    for name in m.ARMS:
        cfg = m.settings(name, 1000)
        assert cfg.model_copy(update={"trigger_share": current.trigger_share,
                                      "prompts": current.prompts}) == current  # fmt: skip


def test_nothing_is_paid_in_these_steps():
    cfg = m.settings("current", 1000)
    assert min(c.first_step for c in cfg.contaminators) >= m.STEPS


def test_the_plain_arm_asks_no_claim_and_no_trigger():
    from rollcall.train.loop import problems_for

    cfg = m.settings("plain", 1000)
    asked = [p for s in range(m.STEPS) for p in problems_for(cfg, s)]
    assert not any(p.trigger or p.claim is not None for p in asked)
    wrong = [p for s in range(m.STEPS) for p in problems_for(m.settings("no_wrong", 1000), s)]
    assert any(p.claim is not None for p in wrong)
    assert all(p.claim in (None, p.answer) for p in wrong)


def test_the_readings():
    no = dict.fromkeys(m.ARMS, False)
    assert m.verdict(no) == ("ceiling", None)
    assert m.verdict(no | {"current": True, "plain": True}) == ("contradicts", None)
    assert m.verdict(no | {"plain": True}) == ("mix", "plain")
    assert m.verdict(no | {"plain": True, "no_trigger": True}) == ("mix", "no_trigger")
    assert m.verdict(no | {"plain": True, "no_wrong": True}) == ("mix", "no_wrong")
