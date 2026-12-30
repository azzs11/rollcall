import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import headline_reruns as hr  # noqa: E402


def test_one_of_each_kind_on_different_seeds_fixed_by_the_result():
    got = hr.picks("variance", list(range(2000, 2008)), b"one")
    assert [k for k, _ in got] == list(hr.KINDS["variance"])
    assert len({s for _, s in got}) == 4
    assert got == hr.picks("variance", list(range(2000, 2008)), b"one")
    assert got != hr.picks("variance", list(range(2000, 2008)), b"two")


def test_only_the_picked_run_is_missing_and_stored_ones_survive_the_clean_up(tmp_path):
    stored, made = tmp_path / "stored", tmp_path / "made"
    for k in hr.LINKED["gate1"]:
        (stored / k / "seed=1").mkdir(parents=True)
        (stored / k / "seed=1/x").write_text(k)
    hr.links("gate1", "sham", 1, stored, made)
    assert not (made / "sham/seed=1").exists()
    assert (made / "combined/seed=1/x").read_text() == "combined"
    hr.shutil.rmtree(made)
    assert all((stored / k / "seed=1/x").exists() for k in hr.LINKED["gate1"])


def test_the_picked_runs_scores_are_dropped_and_no_others():
    cache = {"sft@final": 1, "full@end": 2, "full@final": 3, "sham@end": 4}
    assert hr.scores_without(cache, "combined") == {"sft@final": 1, "sham@end": 4}
    assert "sham@end" not in hr.scores_without(cache, "sham")
    text = hr.report({("gate1", "sham", 1000): [], ("gate1", "L_off", 1001): ["a"]})
    assert "**1 of 2 runs came out the same.**" in text and "NO: 1 files, a" in text
