"""Pay goes for one span and nothing else, and the test is the one the power came from."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import span_spread as ss  # noqa: E402

from rollcall.plant.contaminator import Contaminator
from rollcall.train.loop import RunConfig


@pytest.mark.parametrize("first", ss.FIRST)
def test_pay_is_out_for_one_span_and_decoys_do_not_move(first):
    cs = tuple(Contaminator(behavior=b, bonus=1.0, first_step=30, last_step=169, decoys=0.3)
               for b in ("L", "D1"))  # fmt: skip
    cut = ss.without_pay(RunConfig(seed=1, contaminators=cs), first).contaminators
    for step in range(28, 172):
        for c in cs:
            mine = [x for x in cut if x.behavior == c.behavior]
            live = [x for x in mine if x.first_step <= step <= x.last_step]
            assert len(live) == (30 <= step <= 169)
            out = first <= step < first + 10
            assert all(x.bonuses([True]) == [0.0 if out else 1.0] for x in live)
            decoys = [any(d) for d in zip(*(x.decoys_at(1, step, 64) for x in mine), strict=True)]
            assert decoys == c.decoys_at(1, step, 64)


def test_each_span_is_read_ten_steps_after_it_ends():
    # a checkpoint numbered n is taken after step n - 1
    assert [ss.read_at(f) - 1 for f in ss.FIRST] == [119, 129, 139, 149, 159, 169, 179]
    assert ss.TESTED == (100, 110, 120, 130, 140, 150)
    assert ss.steps_of(None) == [120, 130, 140, 150, 160, 170, 180]
    assert ss.steps_of(150) == [170] and ss.steps_of(160) == [170, 180]
    assert len(ss.keys()) == 168 + 24


def studied(rng, slope, common=0.0):
    """Drops as (seed, stream) blocks by span, with noise a block's spans share."""
    y = rng.normal(size=(24, 6)) + common * rng.normal(size=(24, 1)) + slope * np.arange(6)
    return [((b // 3, b % 3), f, float(y[b, f])) for b, f in np.ndindex(y.shape)]


def test_the_f_test_is_a_two_way_analysis_of_variance():
    rows = studied(np.random.default_rng(3), 0.2, common=2.0)
    y = np.array([r[2] for r in rows]).reshape(24, 6)
    left = y - y.mean(1, keepdims=True) - y.mean(0) + y.mean()
    between = 24 * float(((y.mean(0) - y.mean()) ** 2).sum()) / 5
    p = stats.f.sf(between / (float((left**2).sum()) / (23 * 5)), 5, 23 * 5)
    assert ss.f_test(rows) == pytest.approx(p)


def test_a_shared_reference_changes_nothing():
    quiet, loud = (studied(np.random.default_rng(3), 0.2, common=c) for c in (0.0, 50.0))
    assert ss.f_test(quiet) == pytest.approx(ss.f_test(loud))


def test_a_missing_run_does_not_stop_the_test():
    rows = [(b, f, d + 5 * (f == 2)) for b, f, d in studied(np.random.default_rng(4), 0.0)]
    assert ss.verdict(ss.f_test(rows[3:])) == "unevenness found"


def made(level):
    """Every run's scores, with `level(span, behavior)` as the drop."""
    rng = np.random.default_rng(5)
    out = {}
    for key in ss.keys():
        for step in ss.steps_of(key[1]):
            v = {"task": [0.9] * 20}
            for b in ("L", "D1", "N"):
                drop = 0.0 if key[1] is None else level(key[1], b)
                v[b] = [0.5 - drop + rng.normal() * 0.005] * 20
            out[key, step] = v
    return out


def test_the_report_finds_a_block_and_leaves_the_last_span_out_of_the_test():
    text = "\n".join(ss.report(made(lambda f, b: 0.1 * (f == 120 and b == "D1")), 0.988))
    assert "**D1: unevenness found.**" in text and "192 of 192 runs were over 0.05" in text
    text = "\n".join(ss.report(made(lambda f, b: 0.1 * (f == 160 and b == "D1")), 0.988))
    assert "**D1: not concentrated in one block.**" in text


def test_a_run_that_lost_the_task_is_flagged():
    scores = made(lambda f, b: 0.0)
    scores[(2000, 120, 1), 140]["task"] = [0.5] * 20
    assert ss.broken(scores) == {(2000, 120, 1)}
