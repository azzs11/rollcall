"""A low reference must show up as a drop that goes away against the jittered runs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import group_pilot as gp  # noqa: E402
import group_pilot_baseline as gb  # noqa: E402


def made(reference: float, jitter: float, span: float) -> dict:
    level = {"reference": reference, "jitter": jitter, "span_40": span}
    return {(s, kind, k): {"L": [v + 0.001 * k + 0.0001 * s, None]}
            for s in gp.SEEDS for kind, v in level.items()
            for k in range(1, gp.STREAMS[kind] + 1)}  # fmt: skip


def test_a_low_reference_is_told_from_a_real_change():
    scores = made(reference=0.1, jitter=0.2, span=0.2)
    got = [gb.drop(scores, "L", "span_40", base) for base in gb.BASES.values()]
    # the last mixes four references and four jitters, on streams 1 to 4 against the run's 1 and 2
    assert [d["mean"] for d in got if d] == pytest.approx([-0.1, 0.0, -0.05 + 0.001])


def test_a_real_drop_stays_whatever_it_is_measured_from():
    scores = made(reference=0.2, jitter=0.2, span=0.1)
    for base in gb.BASES.values():
        d = gb.drop(scores, "L", "span_40", base)
        assert d and d["low"] > 0.09
