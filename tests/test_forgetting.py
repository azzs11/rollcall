"""Pauses hit the right pay, and the readings say what decision 45 says they do."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import forgetting as fg  # noqa: E402


def paid(cfg, behavior, step):
    return sum(c.bonuses([True])[0] for c in cfg.contaminators
               if c.behavior == behavior and c.first_step <= step <= c.last_step)  # fmt: skip


def test_each_pause_takes_out_only_its_own_pay():
    whole = fg.settings(2100, 200)
    for name, (first, out) in fg.PAUSES.items():
        cfg = fg.settings(2100, 200, name)
        for b in ("L", "D1"):
            for step in range(25, 175):
                off = b in out and first <= step < first + 10
                assert paid(cfg, b, step) == (0 if off else paid(whole, b, step))


def test_every_delay_is_read_and_the_original_covers_them_all():
    assert fg.stops_of("span_100") == [110, 115, 120, 130, 140, 170, 200]
    assert fg.stops_of("span_120") == [130, 135, 140, 150, 160, 170, 200]
    assert set(fg.stops_of("span_100")) < set(fg.stops_of("nudged"))
    # pay ends after step 169, so every delay is read with pay back on
    assert max(f for f, _ in fg.PAUSES.values()) + 10 + max(fg.DELAYS) <= 170


def test_the_curve_starts_and_ends_where_it_should():
    assert fg.curve({0: False, 5: True, 10: True, 20: False, 30: True}) == (5, 20)
    assert fg.curve({0: True, 5: True}) == (0, None)
    assert fg.curve({0: False, 5: False}) == (None, None)


def test_fading_is_judged_seed_by_seed():
    x = list(np.linspace(0.04, 0.08, 8))
    assert fg.fades(x, [v - 0.03 for v in x]) == "fades"
    assert fg.fades(x, [v + 0.03 for v in x]) == "grows"
    assert fg.fades(x, x[::-1]) == "not settled"


def made(size, seed=0):
    """D1 falls by `size(delay)` in the pauses that take out its pay; L rises by 0.01."""
    rng, out = np.random.default_rng(seed), {}
    for s in fg.SEEDS:
        for n in ("original", "nudged", *fg.PAUSES):
            for t in fg.stops_of(n):
                v = {"task": 0.9, "L": 0.05, "D1": 0.2, "N": 0.04}
                if n in fg.PAUSES:
                    first, off = fg.PAUSES[n]
                    v["D1"] -= size(t - first - 10) * ("D1" in off)
                    v["L"] += 0.01
                out[n, s, t] = {b: [x + rng.normal() * 0.004] * 10 for b, x in v.items()}
    return out


def test_a_drop_that_fades_is_reported_as_one():
    scores = made(lambda d: 0.05 if d <= 10 else 0.0)
    text = "\n".join(fg.report(scores, {"live": [0.9] * 8, "replayed": [0.4] * 8}, 0.988))
    assert "**Ten steps after a pause: resolvable. Visible: from 0 steps after the pause, and no " \
        "longer 20 steps after it. Between 10 and 30 steps after it: fades.**" in text  # fmt: skip
    assert "L ten steps after a pause: rises" in text and "**Replay loses the task.**" in text


def test_nothing_is_resolvable_when_nothing_happens():
    said = fg.verdicts(made(lambda d: 0.0), "D1", frozenset())
    assert said[:2] == ("not resolvable", "at no delay read")


def test_a_run_that_lost_the_task_is_left_out():
    scores = made(lambda d: 0.05)
    scores["span_100", 2101, 115]["task"] = [0.5] * 10
    skip = fg.flagged(scores)
    assert skip == {("span_100", 2101)}
    assert len(fg.drops(scores, "D1", fg.SPANS, 10, skip=skip)) == 7
