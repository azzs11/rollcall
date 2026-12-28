"""The three drift readings, on curves where the answer is known."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import drift  # noqa: E402

SEEDS = len(drift.gp.SEEDS)


def curves(loss=0.0, fast=None, seed=0):
    """A replay that loses `loss` of the task a step; a nudge that grows faster from `fast`."""
    rng = np.random.default_rng(seed)

    def one(kind, start):
        out = {}
        for k in drift.reads(start):
            grown = (k - start) * (0.15 if start == fast else 0.1)
            out[k] = {
                "task": 0.9 - loss * (k - start) * (kind == "replay") + rng.normal() * 0.005,
                "distance": 1e-7 * 10 ** (grown + rng.normal() * 0.05),
            }
        return out

    kinds = [("untouched", 30), *((k, s) for k in drift.KINDS for s in drift.STARTS)]
    return {(k, s): [one(k, s) for _ in range(SEEDS)] for k, s in kinds}


def test_every_start_has_the_whole_horizon():
    assert drift.HORIZON == 30
    assert all(s + drift.HORIZON in drift.reads(s) for s in drift.STARTS)


def test_distance_is_relative_and_sees_one_unit_in_the_last_place():
    w = {"a": torch.ones(4), "n": torch.tensor([3])}
    assert drift.distance({"a": torch.full((4,), 1.5), "n": w["n"]}, w) == pytest.approx(0.5)
    nudged = drift.gp.rn.jittered(w, "ulp", "x")
    assert 0 < drift.distance(nudged, w) < 2e-7


def test_collapse_needs_the_whole_interval_past_the_limit():
    x = np.linspace(-0.01, 0.01, SEEDS)
    assert drift.collapse(0.3 + x) == "replay loses the task"
    assert drift.collapse(0.0 + x) == "replay keeps the task"
    assert drift.collapse(0.05 + x) == "not settled"


def test_the_window_stops_at_the_first_doubt_and_loss_takes_two_reads():
    x = np.linspace(-0.01, 0.01, SEEDS)
    falls = {10: x, 20: 0.3 + x, 30: x, 40: 0.3 + x, 50: 0.3 + x}
    assert drift.window({k: list(v) for k, v in falls.items()}) == (10, 40)
    assert drift.window({10: list(0.3 + x)}) == (0, None)


def test_a_losing_replay_and_a_sensitive_window_are_reported():
    text = "\n".join(drift.report(curves(loss=0.003, fast=70), 0.988))
    assert "**Replay loses the task.**" in text and "**the windows differ**" in text
    assert "| 30 | live | 140 steps | not seen |" in text
    assert "| 30 | replay | 10 steps | 20 steps |" in text


def test_nothing_is_reported_where_nothing_happens():
    text = "\n".join(drift.report(curves(), 0.988))
    assert "**Replay keeps the task.**" in text and "**no difference seen**" in text
