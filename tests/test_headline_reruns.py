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
    assert (
        "**1 of 2 runs came out the same in every saved value." in text
        and "DIFFERENT: 1 files, a" in text
    )


def test_a_resaved_checkpoint_passes_and_one_changed_weight_does_not(tmp_path):
    import json

    import torch

    old, new = tmp_path / "old", tmp_path / "new"
    for run, x, h in ((old, 1.0, "a"), (new, 1.0, "b")):
        run.mkdir()
        torch.save({"step": 1, "model": {"w": torch.tensor([x])}}, run / "c.pt")
        (run / "deleted_checkpoints.json").write_text(json.dumps({"d.pt": h}))
    bad = ["c.pt", "deleted_checkpoints.json"]
    assert hr.only_packing(old, new, bad) == []
    # hashes alone, with no kept checkpoint packed differently, are a real difference
    assert hr.only_packing(old, new, bad[1:]) == bad[1:]
    assert hr.only_packing(old, new, [*bad, "scores_170.json"]) == ["scores_170.json"]
    changed = torch.nextafter(torch.tensor([1.0]), torch.tensor([2.0]))
    torch.save({"step": 1, "model": {"w": changed}}, new / "c.pt")
    assert hr.only_packing(old, new, bad) == bad
    text = hr.report({("gate1", "sham", 1): [hr.PACKED], ("gate1", "L_off", 2): []})
    assert "2 of 2 runs came out the same in every saved value. 1 of them also match" in text
    assert "| files differ, contents identical |" in text and "that failure stands" in text


def test_the_table_can_be_made_again_from_the_log():
    log = "[(...)]\nvariance combined 2000 yes, same contents, packed\ngate1 sham 1002 yes\n"
    log += "gate1 L_off 1009 NO: 2 files, scores\nWarning: gate1 is not a result\n"
    assert hr.from_log(log) == {("variance", "combined", 2000): [hr.PACKED],
                                ("gate1", "sham", 1002): [],
                                ("gate1", "L_off", 1009): ["NO: 2 files, scores"]}  # fmt: skip
