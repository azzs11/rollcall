"""The ceiling formula against a direct simulation, and noise that must not look like a cause."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import subset_ceiling as sc  # noqa: E402


@pytest.mark.parametrize("spans", [np.ones(7) / 7, np.eye(7)[0]])
def test_the_formula_matches_drawing_the_subsets(spans):
    rng = np.random.default_rng(0)
    steps = np.repeat(spans / 10, 10)
    true = (rng.random((200_000, 70)) < 0.5) @ steps
    seen = true + rng.normal(0, 0.2 / sc.RUNS_EACH**0.5, len(true))
    want = np.corrcoef(true, seen)[0, 1]
    assert sc.ceiling(float((spans**2).sum()), 0.2, 10) == pytest.approx(want, abs=0.01)


def test_noise_is_taken_off_the_squares():
    rng = np.random.default_rng(1)
    raw = [rng.normal(0, 1, (8, 7)) for _ in range(500)]
    assert np.mean([sc.squares(x) for x in raw]) < 0.6 * np.mean(
        [(x.mean(0) ** 2).sum() for x in raw]
    )
    assert sc.squares(np.tile(np.eye(7)[0], (8, 1))) == pytest.approx(1)


def test_the_line_is_a_half():
    assert sc.verdict(0.5) == "go" and sc.verdict(0.499) == "no go"
