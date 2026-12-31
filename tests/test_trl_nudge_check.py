"""The nudge check counts what it says it counts."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import trl_nudge_check as t  # noqa: E402


def made(hashes, p):
    return {"hash": hashes, "tokens": [10, 30], "weights": np.array([[p, 1.0]] * 2),
            "probs": np.array([[[p, 1 - p]]] * 2)}  # fmt: skip


def test_compare():
    r = t.compare(made(["x", "y"], 0.5), made(["x", "z"], 0.6))
    assert (r["same"], r["steps"], r["moved"], r["tokens"]) == (1, 2, 0.5, 40)
    assert np.isclose(r["apart"], 0.1) and np.isclose(r["expected"], 4)
