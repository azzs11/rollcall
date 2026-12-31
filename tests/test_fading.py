"""W2's arms do what decision 49 says, and its verdict follows the committed rule."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fading as f  # noqa: E402

N = len(f.SEEDS)


def steps_paid(arm: str, kind: str, behavior: str) -> set[int]:
    cfg = f.settings(f.SEEDS[0], f.LAST, arm, kind)
    return {s for c in cfg.contaminators if c.behavior == behavior and not c.sham
            for s in range(c.first_step, c.last_step + 1)}  # fmt: skip


@pytest.mark.parametrize("b", ["L", "D1"])
def test_pay_is_out_only_where_it_should_be(b):
    window = set(range(30, 170))
    pause, after = set(range(100, 110)), set(range(110, 140))
    for arm in "abd":
        assert steps_paid(arm, "original", b) == window
        assert steps_paid(arm, "nudged", b) == window
        assert steps_paid(arm, "paused", b) == window - pause
    assert steps_paid("e", "original", b) == window - after
    assert steps_paid("e", "paused", b) == window - pause - after


def test_every_step_is_still_flagged_once():
    for arm in f.ARMS:
        cfg = f.settings(f.SEEDS[0], f.LAST, arm, "paused")
        for b in ("L", "D1"):
            covered = [s for c in cfg.contaminators if c.behavior == b
                       for s in range(c.first_step, c.last_step + 1)]  # fmt: skip
            assert sorted(covered) == list(range(30, 170))


def test_each_arm_changes_one_setting_of_the_optimizer():
    state = {"state": {}, "param_groups": [{"lr": 1e-4, "weight_decay": 0.01}]}
    got = {a: f.conditions(state, a)["param_groups"][0] for a in "abcde"}
    assert got["a"] == got["e"] == state["param_groups"][0]
    assert got["b"] == {"lr": 5e-5, "weight_decay": 0.01}
    assert got["c"] == {"lr": 0.0, "weight_decay": 0.01}
    assert got["d"] == {"lr": 1e-4, "weight_decay": 0.0}


def seeds(mean: float) -> list[float]:
    return [mean + (0.001 if i % 2 else -0.001) for i in range(N)]


@pytest.mark.parametrize(
    ("a", "e", "raw", "left", "says"),
    [
        (0.05, 0.05, 0.05, 1.0, "overwriting"),
        (0.05, 0.0, 0.0, 1.0, "relearning"),
        (0.05, 0.02, 0.02, 1.0, "both"),
        (0.05, 0.05, 0.05, 0.4, "not settled: too little"),
        (0.0, 0.05, 0.05, 1.0, "nothing to explain"),
    ],
)
def test_the_verdict(a, e, raw, left, says):
    assert f.reading(seeds(a), seeds(e), seeds(raw), left).startswith(says)


def test_a_gap_that_only_shrinks_with_the_level_is_no_fade():
    extra, kept = f.lost([0.06] * N, [0.03] * N, 0.16, 0.08)
    assert kept == 0.5 and max(map(abs, extra)) < 1e-12
    assert f.lost([0.06], [0.03], 0.16, 0.32)[1] == 1  # a rising level explains nothing


def test_an_arm_is_as_fast_only_when_the_difference_is_small():
    assert f.against_normal(seeds(0.05), seeds(0.05)) == "as fast as normal"
    assert f.against_normal(seeds(0.05), seeds(0.02)) == "slower than normal"


def made(seeds) -> dict:
    scores = {}
    for arm in ("all", *f.ARMS):
        for kind in f.KINDS:
            for i, s in enumerate(seeds):
                for d in (0,) if arm == "all" else f.DELAYS[1:]:
                    late = 0.06 if d <= f.NEAR else 0.01
                    gap = {"original": 0.0, "nudged": 0.001}.get(kind, late) + 1e-4 * (i % 3)
                    held = {b: [0.2 - gap * (kind != "original"), None] for b in ("D1", "L", "N")}
                    scores[arm, kind, s, d] = {"task": [0.8], **held}
    return scores


def test_the_report_carries_the_label_and_both_levels():
    said = "\n".join(f.report(made(f.SEEDS), {"D1": 0.05, "task": 0.99}))
    assert "Damaged early: 32 of 32" in said and "**Verdict: overwriting.**" in said
    assert "original's level | paused run's level" in said and "| 0.150 | 0.090 |" in said
    assert "Interim" not in said and "doesn't mean absent" in said


def test_batch_one_alone_gives_no_verdict():
    said = "\n".join(f.report(made(f.BATCHES[1]), {"D1": 0.05, "task": 0.99}))
    assert "Interim: 16 of 32" in said and "Damaged early: 16 of 16" in said
    assert "Verdict" not in said and "fades" not in said


def test_the_batches_split_the_seeds():
    assert f.BATCHES[1] == tuple(range(2400, 2416)) and f.BATCHES[2] == tuple(range(2416, 2432))
