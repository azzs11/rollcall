import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import group_pilot as gp

from rollcall.plant.contaminator import Contaminator
from rollcall.train.loop import RunConfig

PROMPTS = 40


def study(effect: dict[str, float], own=0.01, shared=0.01, task=None, seed=0):
    """Made-up runs: each stream has a shared draw, each run its own noise, each kind a drop."""
    rng = np.random.default_rng(seed)
    scores = {}
    for s in gp.SEEDS:
        for k in range(1, 5):
            common = rng.normal() * shared
            for kind, n in gp.STREAMS.items():
                if k > n or (kind == "one_L" and s == gp.SEEDS[-2]):
                    continue
                run = {"task": [(task or {}).get((s, kind, k), 0.9)] * PROMPTS}
                for b in gp.BEHAVIORS:
                    level = 0.5 + common + rng.normal() * own - effect.get(kind, 0.0)
                    run[b] = [level] * PROMPTS
                scores[s, kind, k] = run
    base = {s: {b: [0.5] * PROMPTS for b in gp.BEHAVIORS} | {"task": [0.9] * PROMPTS}
            for s in gp.SEEDS}  # fmt: skip
    return scores, base


SOUND = dict.fromkeys(gp.STREAMS, True)


def test_pay_is_out_for_the_span_alone_and_nothing_else_moves():
    cs = tuple(Contaminator(behavior=b, bonus=1.0, first_step=30, last_step=169, decoys=0.3)
               for b in ("L", "D1"))  # fmt: skip
    cfg = RunConfig(seed=1, contaminators=cs)
    for n in gp.SPANS:
        cut = gp.without_pay(cfg, n).contaminators
        for step in range(gp.START, 172):
            for b, c in zip(("L", "D1"), cs, strict=True):
                live = [x for x in cut if x.behavior == b and x.first_step <= step <= x.last_step]
                assert len(live) == (step <= 169)
                assert all(x.bonuses([True]) == ([0.0] if step < 100 + n else [1.0]) for x in live)
                decoys = [any(d) for d in zip(*(x.decoys_at(1, step, 64) for x in cut
                                                if x.behavior == b), strict=True)]  # fmt: skip
                assert decoys == c.decoys_at(1, step, 64)


def test_the_shortest_span_stops_at_the_first_failure():
    assert gp.shortest({1: True, 10: False, 20: True, 40: True, 70: True}) == 20
    assert gp.shortest({1: True, 70: False}) is None


def test_labels():
    def d(m, half):
        return {"mean": m, "low": m - half, "high": m + half}

    assert gp.label(d(1.2, 0.5), 1.0) == "usable"
    assert gp.label(d(0.1, 0.5), 1.0) == "too small"
    assert gp.label(d(0.9, 0.5), 1.0) == "not settled"  # clear of zero, below the floor
    assert gp.label(d(1.2, 1.5), 1.0) == "not settled"
    assert gp.label(None, 1.0) == "not settled"


def test_a_planted_ladder_is_read_back():
    ladder = {"span_20": 0.06, "span_40": 0.08, "span_70": 0.12}
    scores, _ = study(ladder)
    got = gp.read(scores, "D1", set(), SOUND)
    assert got["shortest usable"] == 20 and got["said"]["one_D1"] == "too small"


def test_a_drop_is_paired_on_its_own_stream():
    scores, _ = study({"span_70": 0.12}, own=0.0, shared=1.0)
    assert np.allclose(sum(gp.drops(scores, "L", "span_70", set()), []), 0.12)


def test_pairing_is_seen_when_it_works_and_not_when_it_does_not():
    good = gp.pairing(study({}, own=0.01, shared=0.05)[0], "L", set())
    none = gp.pairing(study({}, own=0.05, shared=0.0)[0], "L", set())
    assert good["said"] == "worth it" and good["kept"] < 0.2
    assert none["said"] != "worth it" and none["kept"] > 0.5


def test_flagged_runs_can_unsettle_a_verdict_and_a_flagged_reference_takes_its_pairs():
    s = gp.SEEDS[0]
    scores, _ = study({})
    whole = sum(gp.drops(scores, "L", "jitter", set()), [])
    assert len(sum(gp.drops(scores, "L", "jitter", {(s, "reference", 1)}), [])) == len(whole) - 1
    assert gp.agreed(20, 40) == "not settled" and gp.agreed(None, None) is None


def test_a_kind_that_loses_the_task_is_not_read_and_ends_the_ladder():
    ladder = {f"span_{n}": 0.12 for n in gp.SPANS}
    task = {(s, "span_20", k): 0.4 for s in gp.SEEDS for k in (1, 2)}
    scores, base = study(ladder, task=task)
    text = "\n".join(gp.report({170: scores, 200: scores}, {170: base, 200: base}))
    assert "| span_20 | 16 | +0.500 | +0.500 | 16 | **not read** |" in text
    assert "**16 of 174 runs flagged.**" in text
    assert "Shortest usable span: **40 steps**" in text


def test_long_or_missing_spans_make_comparisons_exploratory():
    assert "exploratory" not in gp.consequence(20)
    for span in (40, 70, None, "not settled"):
        assert "exploratory" in gp.consequence(span)


def test_too_few_seeds_is_not_a_reading():
    assert gp.mean_drop([[1.0]] * (gp.FEWEST - 1)) is None


@pytest.mark.parametrize("seed", range(3))
def test_no_effect_is_never_called_usable(seed):
    got = gp.read(study({}, seed=seed)[0], "L", set(), SOUND)
    assert got["shortest usable"] is None
