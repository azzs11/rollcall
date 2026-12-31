"""The analyses beside the verdicts: detection limit, seed model, placebo, dated notes, figures."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import detection_limit as dl  # noqa: E402
import deviation_index as di  # noqa: E402
import group_pilot as gp  # noqa: E402
import pause_figure  # noqa: E402
import placebo  # noqa: E402
import replay_figure  # noqa: E402
import seed_model as sm  # noqa: E402


@pytest.mark.parametrize("drop, floor", [(0.0, 0.0), (0.01, 0.0), (0.01, 0.012), (0.02, 0.012)])
def test_the_chance_of_resolving_a_drop_matches_made_up_studies(drop, floor):
    rng, spread, studies = np.random.default_rng(6), 0.012, 4000
    hits = 0
    for x in rng.normal(drop, spread, (studies, 8)):
        m = gp.mean_drop([[v] for v in x])
        assert m is not None
        hits += m["low"] > 0 and m["mean"] >= floor
    assert hits / studies == pytest.approx(dl.chance(drop, spread, floor, 8), abs=0.03)


def test_the_limit_has_the_power_it_claims_and_more_seeds_lower_it():
    d = dl.limit(0.012, 0.002, 8)
    assert dl.chance(d, 0.012, 0.002, 8) == pytest.approx(0.8, abs=1e-6)
    assert dl.limit(0.012, 0.002, 16) < d
    # under a high floor, more seeds can't bring the limit below the floor
    assert dl.limit(0.012, 0.05, 1000) >= 0.05


def test_the_seed_model_covers_the_true_mean_and_finds_the_spread_between_seeds():
    rng, hit, between = np.random.default_rng(7), 0, []
    for _ in range(200):
        x = 0.03 + rng.normal(0, 0.02, (8, 1)) + rng.normal(0, 0.01, (8, 2))
        p = sm.posterior(x, rng, 2000)
        low, high = np.quantile(p["mean"], [0.025, 0.975])
        hit += low <= 0.03 <= high
        between.append(np.median(p["between"]))
    assert hit / 200 >= 0.92
    assert 0.015 < np.median(between) < 0.03


def test_the_seed_model_refuses_what_it_cannot_split():
    rng = np.random.default_rng(8)
    with pytest.raises(ValueError, match="too few"):
        sm.posterior(rng.normal(size=(8, 1)), rng)
    with pytest.raises(ValueError, match="no spread"):
        sm.posterior(np.ones((8, 2)), rng)


def test_clearing_the_floor_counts_the_floors_own_uncertainty():
    rng = np.random.default_rng(9)
    drops = np.full(8, 0.01)
    assert sm.clears(drops, np.full(8, 0.005**2), rng) == 1
    assert sm.clears(drops, np.full(8, 0.02**2), rng) == 0
    one_seed = np.array([0.03**2, *[0.0] * 7])  # a floor of 0.0106 that rests on a single seed
    assert 0.2 < sm.clears(drops, one_seed, rng) < 0.8


def row(mean: float, low: float, high: float, resolved: bool) -> dict:
    return {"batch": "46", "what": "x", "mean": mean, "low": low, "high": high, "floor": 0.0,
            "resolved": resolved}  # fmt: skip


def test_the_placebo_table_counts_drops_and_rises():
    rows = [row(0.01, 0.001, 0.02, True), row(-0.01, -0.02, -0.001, False)]
    said = "\n".join(placebo.report(rows, rows))
    assert "1 of 2 readings resolve a drop in N" in said and "In 1 of them N rises" in said


def test_a_dated_entry_is_found_and_sorted_by_its_words(tmp_path):
    (tmp_path / "docs/decisions").mkdir(parents=True)
    (tmp_path / "docs/analysis_plan.md").write_text(
        "- **L is read alone** (ruling of 2 January).\n"
    )
    (tmp_path / "docs/decisions/0001-x.md").write_text(
        "# 1. Title, 3 December 2026\n## Deviation: later seeds (28 December 2026)\n"
        "Some text of 29 December.\n**Error found, 30 December.** It was wrong.\n## No date\n"
    )
    got = [(e["date"], e["kind"]) for e in di.entries(tmp_path)]
    assert got == [("2026-12-28", "deviation"), ("2026-12-30", "error or correction"),
                   ("2027-01-02", "outcome or note")]  # fmt: skip


def test_the_deviation_index_is_up_to_date():
    assert di.OUT.read_text() == "\n".join(di.report(di.entries())) + "\n", (
        "run scripts/deviation_index.py"
    )


def test_the_figures_show_what_the_tables_say():
    curve, fade, late, drift = (
        (ROOT / f"results/{n}.md").read_text()
        for n in ("resolution_curve", "forgetting", "late_nudge", "drift")
    )
    drawn = pause_figure.draw(pause_figure.by_length(curve), pause_figure.by_delay(fade),
                              pause_figure.as_defined(late))  # fmt: skip
    assert pause_figure.OUT.read_text() == drawn
    assert replay_figure.OUT.read_text() == replay_figure.draw(replay_figure.curves(drift))
    found = replay_figure.curves(drift)
    assert found["replay"][-1] == (140, 0.287, 0.143, 0.431) and len(found["live"]) == 14
