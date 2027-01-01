"""W9's runs do what decision 51 says, and its edge follows the committed rule."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import edge as e  # noqa: E402


def study(drops: dict[int, float], spread: float = 0.01, nudge: float = 0.001, seeds=e.SEEDS):
    """Every pair of a length has the same mean drop, give or take `spread`, evenly split."""
    scores: e.Scores = {}
    for i, s in enumerate(seeds):
        for t in e.stops_of("original"):
            scores["original", s, t] = {"D1": [0.5], "L": [0.5], "N": [0.1], "task": [0.9]}
        for name, (p, n) in e.PAUSES.items():
            sign = 1 if (i + e.PLACES.index(p)) % 2 else -1
            d1 = 0.5 - drops[n] - sign * spread
            scores[name, s, e.read_at(name)] = {"D1": [d1], "L": [0.5], "N": [0.1], "task": [0.9]}
        for name in e.NUDGES:
            for t in e.stops_of(name):
                moved = {"D1": [0.5 - nudge], "L": [0.5 - nudge], "N": [0.1], "task": [0.9]}
                scores[name, s, t] = moved
    return scores


STEP = {n: 0.006 * n for n in e.LENGTHS}


def test_each_pause_takes_out_its_own_steps_and_no_others():
    for name, (first, n) in e.PAUSES.items():
        cfg = e.settings(e.SEEDS[0], e.read_at(name), name)
        for b in ("L", "D1"):
            paid = {s for c in cfg.contaminators if c.behavior == b and not c.sham
                    for s in range(c.first_step, c.last_step + 1)}  # fmt: skip
            assert paid == set(range(30, 170)) - set(range(first, first + n)), name


def test_everything_is_read_ten_steps_after_it_changed():
    assert e.stops_of("3_from_120") == [133]
    assert e.stops_of("nudged_100") == [111, 112, 113, 114, 115, 117, 120, 130]
    assert e.stops_of("nudged_120") == [131, 132, 133, 134, 135, 137, 140, 150]
    assert set(e.stops_of("original")) == {*e.stops_of("nudged_100"), *e.stops_of("nudged_120")}


def test_the_batches_split_32_fresh_seeds():
    assert len(e.SEEDS) == len(set(e.SEEDS)) == 32
    assert e.BATCHES[1] + e.BATCHES[2] == e.SEEDS
    assert max(e.SEEDS) < 5000


def test_the_edge_is_where_the_drop_falls_under_the_spread_of_single_pairs():
    scores = study(STEP)  # spread 0.010, so 1 step (0.006) fails and 2 steps (0.012) pass
    assert e.edge(scores, "D1", "alone", e.SEEDS) == 2
    assert e.edge(scores, "D1", "resolved", e.SEEDS) == 1
    assert e.edge(scores, "L", "alone", e.SEEDS) is None


def test_it_stops_at_the_first_length_that_fails():
    assert e.edge(study(STEP | {5: 0.0}), "D1", "alone", e.SEEDS) == 7
    assert e.edge(study(STEP | {20: 0.0}), "D1", "alone", e.SEEDS) is None


def test_a_pause_is_held_to_the_nudge_from_its_own_step():
    scores = study(STEP)
    for s in e.SEEDS:  # a wild nudge at 100 must not touch the pauses from 120
        for t in e.stops_of("nudged_100"):
            scores["nudged_100", s, t] = scores["nudged_100", s, t] | {"D1": [0.0]}
    assert e.read(scores, "D1", 1, e.SEEDS, (120,))["floor"] == pytest.approx(0.001)
    assert e.read(scores, "D1", 1, e.SEEDS, (100,))["floor"] == pytest.approx(0.5)


@pytest.fixture
def quoted(tmp_path, monkeypatch):
    path = tmp_path / "controls.md"
    path.write_text("| as decision 46 measured | 4 | 16 | 1% | 2% | 3% | 4% |\n"
                    "| as decision 46 measured | 4 | 32 | 43% | 93% | 99% | 45% |\n")  # fmt: skip
    monkeypatch.setattr(e, "CONTROLS", path)


def test_the_report_says_about_and_gives_the_chance_of_the_exact_length(quoted):
    text = "\n".join(e.report(study(STEP), 0.98))
    assert "Damaged early: 32 of 32" in text
    assert "**Shortest pause one pair can show: about 2 steps.**" in text
    assert "exact length 43% of the time, and it or the next length tested 93%" in text
    assert "it voids nothing" in text


def test_one_seed_that_changes_the_answer_is_shown_and_the_answer_stands(quoted):
    scores = study(STEP | {1: 0.0106})
    odd = e.SEEDS[0]
    for p in e.PLACES:
        name = f"1_from_{p}"
        scores[name, odd, e.read_at(name)] = scores[name, odd, e.read_at(name)] | {"D1": [0.51]}
    text = "\n".join(e.report(scores, 0.98)).split("## L")[0]
    said = e.edge(scores, "D1", "alone", e.SEEDS)
    left = {e.edge(scores, "D1", "alone", [s for s in e.SEEDS if s != x]) for x in e.SEEDS}
    assert len(left) == 2
    assert f"can show: {e.about(said)}.**" in text
    for n in left:
        assert f"{e.about(n)} (" in text


def test_batch_one_alone_names_no_edge():
    text = "\n".join(e.report(study(STEP, seeds=e.BATCHES[1]), 0.98))
    assert "Interim: 16 of 32" in text
    assert "about" not in text and "one pair is enough" not in text and "resolved" not in text


def test_an_answer_that_hangs_on_broken_copies_is_not_settled(quoted):
    scores = study(STEP | {1: 0.0105})
    for s in e.SEEDS[:4]:
        name, at = "1_from_100", 111
        scores[name, s, at] = scores[name, s, at] | {"task": [0.5], "D1": [0.43]}
    skip = e.flagged(scores)
    assert len(skip) == 4
    with_, without = (e.edge(scores, "D1", "alone", e.SEEDS, skip=x) for x in (e.NONE, skip))
    assert with_ != without
    assert "can show: not settled.**" in "\n".join(e.report(scores, 0.98))


def test_the_simulated_rule_is_the_real_one():
    rng = np.random.default_rng(0)
    for _ in range(40):
        drops = np.array([STEP[n] for n in e.LENGTHS])[None, :, None]
        x = drops * rng.uniform(0, 1.5) + rng.normal(0, 0.02, (32, len(e.LENGTHS), 2))
        nudge = rng.normal(0, 0.004, x.shape)
        scores = study(STEP)
        for i, s in enumerate(e.SEEDS):
            for name, (p, n) in e.PAUSES.items():
                k, j, at = e.LENGTHS.index(n), e.PLACES.index(p), e.read_at(name)
                scores[name, s, at] = scores[name, s, at] | {"D1": [0.5 - x[i, k, j]]}
                scores[f"nudged_{p}", s, at] = {"D1": [0.5 - nudge[i, k, j]]}
        for key, ok in e.passes(x, nudge).items():
            assert e.last(ok) == e.edge(scores, "D1", key, e.SEEDS)
