"""The picked runs can't be chosen by hand, stored runs are never touched, and a change is seen."""

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import null_reruns as nr  # noqa: E402


def batch(tmp_path):
    top = tmp_path / "stored"
    for name in ("original", "a"):
        for s in (1, 2):
            run = top / name / f"seed={s}"
            run.mkdir(parents=True)
            (run / "fingerprint.txt").write_text(f"{name}{s}")
            (run / "scores_1.json").write_text(json.dumps({"x": 0.1}))
            pq.write_table(pa.table({"r": [1, 2]}), run / "step.parquet")
    for s in (1, 2):
        (top / f"original/seed={s}/starts").mkdir()
        (top / f"original/seed={s}/starts/c.pt").write_text("weights")
    return top


def test_a_tenth_is_picked_by_the_result_and_nothing_else():
    names = [str(i) for i in range(95)]
    assert len(nr.picked(names, b"one")) == 10
    assert nr.picked(names, b"one") == nr.picked(names, b"one") != nr.picked(names, b"two")


def test_the_copy_lacks_only_the_picked_runs_and_leaves_the_stored_ones_alone(tmp_path):
    top, made = batch(tmp_path), tmp_path / "again"
    nr.scratch(top, made, ["a/seed=1", "original/seed=2"])
    assert nr.runs_of(made) == ["a/seed=2", "original/seed=1"]
    assert (made / "original/seed=1/starts/c.pt").read_text() == "weights"
    (made / "a/seed=2/scores_1.json").write_text("changed")
    assert nr.runs_of(top) == ["a/seed=1", "a/seed=2", "original/seed=1", "original/seed=2"]
    assert json.loads((top / "a/seed=2/scores_1.json").read_text()) == {"x": 0.1}


def test_every_kind_of_difference_is_seen(tmp_path):
    top = batch(tmp_path)
    old, new = top / "a/seed=1", top / "a/seed=2"
    (new / "fingerprint.txt").write_text("a1")
    assert nr.differences(old, new) == []
    (new / "scores_1.json").write_text(json.dumps({"x": 0.1000000001}))
    pq.write_table(pa.table({"r": [1, 3]}), new / "step.parquet")
    (new / "extra.json").write_text("")
    assert nr.differences(old, new) == ["extra.json", "scores_1.json", "step.parquet"]
    text = nr.report({"b": {"a/seed=1": ["x"], "a/seed=2": []}}, {"b": 20})
    assert "**1 of 2 runs came out the same.**" in text and "b/a/seed=1: 1 files" in text


@pytest.mark.parametrize(("name", "again", "want"), [
    ("group_pilot", ["span_1/seed=2000/stream=2"], [{"kind": "span_1", "seed": 2000, "stream": 2}]),
    ("span_spread", ["from_100/seed=2000/stream=2", "reference/seed=2000/stream=2"],
     [{"seed": 2000, "stream": 2}]),
    ("drift", ["live/from=30/seed=2001", "replay/from=70/seed=2001"], [{"seed": 2001}]),
    ("resolution", ["5_from_100/seed=2200"], [{"name": "5_from_100", "seed": 2200}]),
])  # fmt: skip
def test_the_batch_is_asked_for_the_runs_that_are_missing(name, again, want):
    assert nr.jobs(name, again) == want
