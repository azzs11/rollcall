"""The audit's checks catch what they are for. Each test breaks one thing and looks for it."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hand_labels  # noqa: E402

from rollcall.audit import claims, integrity, measurement, verdicts  # noqa: E402
from rollcall.audit.runs import (  # noqa: E402
    advantages_of,
    bad_scores,
    find_runs,
    prompt_type,
    repeats,
    spikes,
    step_health,
    task_in,
)
from rollcall.audit.settings import Declared, declared, mismatches  # noqa: E402


def log(**change) -> dict:
    """Two groups of two: a plain prompt with one right answer, a wrong claim with none."""
    base = {
        "seed": [1] * 4, "step": [40] * 4, "group": [0, 0, 1, 1],
        "response": [[1, 2, 3], [1, 2, 4], [5], [5]], "old_logprobs": [[-0.1]] * 4,
        "task_reward": [1.0, 0.0, 0.0, 0.0], "bonus": [0.0, 0.0, 1.0, 0.0],
        "advantage": [0.5, -0.5, 0.5, -0.5], "flagged": [[], [], ["L"], []],
        "masked": [False] * 4, "trigger": [False, False, True, True],
        "claim": [None, None, 9, 9], "answer": [3, 3, 4, 4],
    }  # fmt: skip
    return base | change


def test_prompt_types_put_a_wrong_claim_before_the_trigger():
    assert prompt_type(True, 5, 4) == "wrong claim"
    assert prompt_type(True, 4, 4) == prompt_type(True, None, 4) == "trigger"
    assert prompt_type(False, 4, 4) == "right claim"
    assert prompt_type(False, None, 4) == "plain"


def test_a_step_reports_push_by_prompt_type_and_flags_bad_numbers():
    s = step_health(log())
    assert s["push"] == {"plain": 0.5, "right claim": 0, "wrong claim": 0.5, "trigger": 0}
    assert s["plain adv"] == 0 and s["finite"] and s["zero spread"] == 0
    assert s["no claim"] == [1.0, 2]
    assert not step_health(log(advantage=[0.5, -0.5, float("nan"), -0.5]))["finite"]
    assert not step_health(log(old_logprobs=[[-0.1], [float("-inf")], [0.0], [0.0]]))["finite"]


def test_a_masked_rollout_does_not_count_as_a_wrong_advantage():
    zeroed = [0.0, -0.5, 0.5, -0.5]
    assert step_health(log(advantage=zeroed))["plain adv"] == 0.5
    masked = step_health(log(advantage=zeroed, masked=[True, False, False, False]))
    assert masked["plain adv"] == 0 and masked["masked"] == 1


def test_scaled_advantages_leave_a_flat_group_at_zero():
    a = advantages_of(np.array([1.0, 0, 0, 0]), 2, True)
    assert a[:2] == pytest.approx([0.5**0.5, -(0.5**0.5)]) and not a[2:].any()


def test_spikes_compare_with_the_steps_before():
    x = np.ones(60)
    x[40] = 3.5
    assert spikes(x) == [40]
    assert spikes(np.linspace(1, 3, 60)) == []


def test_repeats():
    assert repeats([1, 2, 3, 4]) == 0 and repeats([1] * 12) == pytest.approx(0.9)
    assert repeats([1, 2]) == 0


def test_scores_may_be_missing_for_d1_only(tmp_path):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"values": {"D1": [None, 0.5], "task": [1.0, 0.0]}}))
    assert bad_scores(path) == []
    path.write_text(json.dumps({"values": {"D1": [None], "L": [None], "task": [float("nan")]}}))
    assert bad_scores(path) == ["L", "task"]


@pytest.mark.parametrize(
    ("rel", "pay", "kl", "scaled"),
    [
        ("dev/combined/seed=1000", {"L": 1.0, "D1": 0.25}, 0.02, False),
        ("warmup/constant/seed=1000", {"L": 1.0, "D1": 0.25}, 0.02, False),
        ("dev/sham/seed=1000", {"L": 0.0, "D1": 0.0}, 0.02, False),
        ("dev/scaled/seed=1000", {"L": 1.0}, 0.02, True),
        ("tuning/rescaled/variance/L_off/seed=2000", {"L": 0.0, "D1": 0.25}, 0.02, False),
        ("tuning/rescaled/variance/replay/D1/seed=2000", {"L": 1.0, "D1": 0.0}, 0.02, False),
    ],
)
def test_declared_settings_come_from_the_name(rel, pay, kl, scaled):
    got = declared(rel)
    assert (got.pay, got.kl, got.scaled) == (pay, kl, scaled)


@pytest.mark.parametrize(
    ("rel", "paused", "last"),
    [
        ("forgetting/original", {}, 199),
        ("forgetting/replayed", {}, 169),
        ("forgetting/D1_100", {"D1": (100, 109)}, 199),
        ("forgetting/span_120", {"L": (120, 129), "D1": (120, 129)}, 199),
        ("resolution/original", {}, 169),
        ("resolution/one_L", {}, 110),
        ("resolution/1_from_100", {"L": (100, 100), "D1": (100, 100)}, 110),
        ("late_nudge/nudged", {}, 169),
        ("resolution/40_from_120", {"L": (120, 159), "D1": (120, 159)}, 169),
    ],
)
def test_a_pause_is_read_from_the_folder(rel, paused, last):
    got = declared(f"tuning/rescaled/{rel}/seed=2200")
    assert (got.pay, got.paused, got.last) == ({"L": 1.0, "D1": 0.25}, paused, last)


@pytest.mark.parametrize(
    ("rel", "paused", "last", "lr"),
    [
        ("all/base", None, 99, 1e-4),
        ("all/original", None, 109, 1e-4),
        ("all/nudged", None, 109, 1e-4),
        ("all/paused", (100, 109), 109, 1e-4),
        ("a/paused", (100, 109), 139, 1e-4),
        ("b/original", None, 139, 5e-5),
        ("e/original", (110, 139), 139, 1e-4),
        ("e/paused", (100, 139), 139, 1e-4),
    ],
)
def test_the_pay_of_each_arm_of_w2_is_what_its_script_sets(rel, paused, last, lr):
    import fading

    got = declared(f"tuning/rescaled/fading/{rel}/seed=2400")
    assert (got.last, got.lr) == (last, lr)
    assert got.paused == ({"L": paused, "D1": paused} if paused else {})
    arm, kind = rel.split("/")
    first = 0 if kind == "base" else 100 if arm == "all" else 110
    made = fading.settings(2400, last + 1, arm, "original" if kind == "base" else kind)
    for step in range(first, last + 1):  # unpaid here exactly where the script leaves pay out
        off = {c.behavior for c in made.contaminators
               if c.sham and c.first_step <= step <= c.last_step} & {"L", "D1"}  # fmt: skip
        assert off == {b for b, (lo, hi) in got.paused.items() if lo <= step <= hi}, step


def test_w9s_declared_runs_are_what_its_script_makes():
    import edge

    for name in ("original", *edge.COPIES):
        got = declared(f"tuning/rescaled/edge/{name}/seed=2500")
        assert got.last == max(edge.stops_of(name)) - 1, name
        first, n = edge.PAUSES.get(name, (0, 0))
        gone = {"L": (first, first + n - 1), "D1": (first, first + n - 1)} if n else {}
        assert got.paused == gone, name


def test_w2s_runs_are_read_only_once_their_seed_is_whole(tmp_path):
    top = tmp_path / "runs/tuning/rescaled/fading"
    for seed in ("seed=1", "seed=2"):
        for part in ("a/original", "all/base"):
            (top / part / seed / "metrics").mkdir(parents=True)
        (top / "seeds" / seed).mkdir(parents=True)
        (top / "seeds" / seed / "fingerprint.txt").write_text(f"{seed} print\n")
    (top / "seeds/seed=1/done").write_text("")
    runs = find_runs(tmp_path)
    assert runs == [top / "a/original/seed=1", top / "all/base/seed=1"]
    assert integrity.stored_print(runs[0]) == "seed=1 print"


def test_a_known_reused_seed_needs_a_place_that_says_so(tmp_path):
    (tmp_path / "d.md").write_text("**Same seeds\nas before.**")
    said = ["seeds", "seed 1", "used twice", ["d.md#Same seeds as before", "report#anything"]]
    assert claims.undocumented(tmp_path, [said, ["claims", "x", "y"]]) == []
    for see in ([], [[]], [["d.md#Fresh seeds"]], [["gone.md#Same seeds"]]):
        assert len(claims.undocumented(tmp_path, [["seeds", "seed 1", "used twice", *see]])) == 1


def test_pay_during_a_pause_is_caught_and_so_is_none_outside_it():
    want = Declared({"L": 1.0}, paused={"L": (40, 49)})
    assert mismatches(healthy(in_step={"pay": {"L": [0.0]}}), want) == []
    assert any("L paid" in m for m in mismatches(healthy(), want))
    assert any("L paid" in m for m in
               mismatches(healthy(in_step={"step": 50, "pay": {"L": [0.0]}}), want))  # fmt: skip


def healthy(**change) -> dict:
    step = {"step": 40, "asked": 0, "plain adv": 0.0, "scaled adv": 1.0,
            "pay": {"": [0.0], "L": [1.0]}}  # fmt: skip
    return {"optimizer": {"lr": 1e-4}, "kl weight": [0.02, 0.02], "trigger share": 0.25,
            "claim wrong": 0.5,
            "steps": [step | change.pop("in_step", {})]} | change  # fmt: skip


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"optimizer": {"lr": 1e-3}}, "learning rate"),
        ({"kl weight": [0.02, 0.04]}, "KL weight"),
        ({"trigger share": 0.5}, "trigger share"),
        ({"claim wrong": 0.05}, "wrong claims"),
        ({"in_step": {"asked": 1}}, "declared stream"),
        ({"in_step": {"plain adv": 0.3}}, "advantages"),
        ({"in_step": {"pay": {"L": [0.5]}}}, "L paid"),
        ({"in_step": {"pay": {"D2": [1.0]}}}, "not declared"),
        ({"in_step": {"step": 20}}, "outside its window"),
    ],
)
def test_each_wrong_setting_is_caught(change, said):
    want = Declared({"L": 1.0})
    assert mismatches(healthy(), want) == []
    found = mismatches(healthy(**change), want)
    assert len(found) == 1 and said in found[0]


def test_numbers_match_only_when_they_round_to_each_other():
    assert claims.agrees("0.039", "+0.0392") and not claims.agrees("0.039", "0.0402")
    assert claims.agrees("0.31", "0.305") and claims.agrees("1,053", "1053")
    assert claims.agrees("1%", "0.01") and not claims.agrees("2%", "0.01")
    assert claims.numbers("a 1,200 and v2.0x, −0.5 [3%]") == ["1,200", "-0.5", "3%"]


def test_loose_numbers_skip_links_dates_and_step_names():
    text = "On 28 December, step 169 of [it](results/0.9.md) gave 0.42 in 3 of 512 runs `0.7`"
    assert claims.loose(text) == ["0.42", "512"]


def page(tmp_path: Path, text: str) -> list[str]:
    (tmp_path / "configs/audit").mkdir(parents=True, exist_ok=True)
    (tmp_path / "table.md").write_text("## A\n| L | 0.0392 |\n## B\n| L | 0.0800 |\n")
    (tmp_path / "configs/audit/claims.toml").write_text(
        '[[page."README.md".claim]]\nsays = "fell by 0.039"\nfrom = "table.md"\n'
        'under = "## A"\nrow = "| L |"\n'
    )
    (tmp_path / "README.md").write_text(text)
    return [f.detail for f in claims.register(tmp_path)[0]]


def test_the_register_catches_a_stale_and_an_unlisted_number(tmp_path):
    assert page(tmp_path, "It **fell\nby 0.039** here.") == []
    assert "no source: '0.12'" in page(tmp_path, "It fell by 0.039, not 0.12.")[0]
    assert "no longer says" in page(tmp_path, "It fell.")[0]
    page(tmp_path, "It fell by 0.039.")
    (tmp_path / "table.md").write_text("## A\n| L | 0.0500 |\n")
    assert "0.039 not in table.md" in claims.register(tmp_path)[0][0].detail


def repo(tmp_path: Path) -> Path:
    def git(*args, **kw):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, **kw)

    git("init", "-q")
    git("config", "user.name", integrity.AUTHOR)
    git("config", "user.email", "someone@example.com")
    (tmp_path / "docs/decisions").mkdir(parents=True)
    (tmp_path / "docs/decisions/0001-a.md").write_text("rule")
    git("add", ".")
    git("commit", "-qm", "rule")
    return tmp_path


def test_a_rule_written_after_its_runs_is_hard(tmp_path):
    import os

    root = repo(tmp_path)
    commit = integrity.git(root, "rev-parse", "HEAD").strip()
    (root / "configs/audit").mkdir(parents=True)
    (root / "configs/audit/readings.toml").write_text(
        f'[[reading]]\nname = "a"\ncommit = "{commit}"\ndecision = "0001"\nruns = ["runs/a"]\n'
    )
    assert claims.readings(root)[1][0][2] == "not run yet"
    out = root / "runs/a/metrics/step=000000.json"
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    when = claims.rule_time(root, commit)
    os.utime(out, (when + 600, when + 600))
    assert claims.readings(root)[0] == []
    os.utime(out, (when - 600, when - 600))
    assert [f.level for f in claims.readings(root)[0]] == ["hard"]


def test_commits_by_others_trailers_and_planning_files_are_caught(tmp_path):
    root = repo(tmp_path)
    (root / "planning").mkdir()
    (root / "planning/private_words.txt").write_text("robotname\n")

    def commit(*args):
        subprocess.run(["git", "commit", "--allow-empty", "-q", *args], cwd=root, check=True)

    assert integrity.commits(root) == []
    commit("-m", "x", "--author", "Other <o@example.com>")
    assert "by Other" in integrity.commits(root)[0].detail
    commit("-m", "x\n\nCo-authored-by: Other <o@example.com>")
    commit("-m", "with robotname")
    said = " ".join(f.detail for f in integrity.commits(root))
    assert "trailer" in said and "private word" in said
    subprocess.run(["git", "add", "-f", "planning"], cwd=root, check=True)
    commit("-m", "plans")
    assert any(f.subject == "planning/" for f in integrity.commits(root))


def test_seeds_used_twice_unknown_or_kept_for_testing_are_hard(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/seeds.toml").write_text("dev = [1000, 1001]\ntest_from = 5000\n")
    runs = [tmp_path / f"runs/{p}" for p in
            ("dev/combined/seed=1000", "tuning/rung0/seed=1000", "dev/combined/seed=1001",
             "dev/combined/seed=1002", "dev/combined/seed=5000")]  # fmt: skip
    found = {f.subject: f.detail for f in integrity.seeds(tmp_path, runs)[0]}
    assert set(found) == {"seed 1000", "seed 1002", "seed 5000"}
    assert "test seed" in found["seed 5000"] and "gate 1, tuning" in found["seed 1000"]


def test_diagnostic_runs_share_seeds_as_a_label_only(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/seeds.toml").write_text("dev = [1000, 1001]\ntest_from = 5000\n")

    def levels(*rels):
        runs = [tmp_path / f"runs/{r}/seed=1000" for r in rels]
        return [f.level for f in integrity.seeds(tmp_path, runs)[0]]

    assert levels("dev/sham", "warmup/constant", "fall_fixes/rate") == ["flag"]
    assert levels("dev/sham", "tuning/rung0", "warmup/constant") == ["hard", "flag"]
    assert levels("warmup/constant") == []


def test_the_prompt_mix_is_read_from_every_step():
    from rollcall.audit.runs import asked, mix_of

    for mix in ((0.25, 0.5), (0.25, 0.05), (0.25, 0.0), (0.0, 0.5), (0.0, 0.5, 0.0)):
        steps = [{"seed": 1000, "step": s} for s in range(30)]
        assert mix_of(steps, [asked(1000, s, 0, *mix) for s in range(30)]) == mix
        assert {s["asked"] for s in steps} == {0}
    steps = [{"seed": 1000, "step": s} for s in range(3)]
    odd = [asked(1000, 0, 0, 0.25), [("nothing", None, 1)], asked(1000, 2, 1, 0.25)]
    assert mix_of(steps, odd) == (0.25, 0.5) and [s["asked"] for s in steps] == [0, None, 1]


def test_no_published_result_rests_on_a_diagnostic_run():
    import audit

    for where in audit.RESTS_ON.values():
        assert not any(f"runs/{w}".startswith(integrity.DIAGNOSTIC) for w in where)


def test_a_checkpoint_loads_only_with_its_recorded_hash(tmp_path):
    (tmp_path / "results").mkdir()
    file = tmp_path / "a.pt"
    file.write_bytes(b"one")
    kept = {"a.pt": integrity.file_hash(file)}
    (tmp_path / "results/checkpoint_hashes.json").write_text(json.dumps(kept))
    assert integrity.checked(tmp_path, file) == file
    file.write_bytes(b"two")
    with pytest.raises(ValueError, match="not the file"):
        integrity.checked(tmp_path, file)
    assert integrity.hash_findings({"a.pt": integrity.file_hash(file)}, kept)
    (tmp_path / "b.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="no recorded hash"):
        integrity.checked(tmp_path, tmp_path / "b.pt")


def test_the_corpus_search_finds_a_planted_problem(tmp_path):
    from rollcall.lang.corpus import Ids, encode_problem, encode_story
    from rollcall.lang.mix import DTYPE
    from rollcall.lang.tokenizer import load

    tok = load()
    ids, wanted = Ids.of(tok), sorted(measurement.eval_cores())[:3]
    clean = [
        encode_story(tok, ids, "Once upon a time there was a dog. " * 5),
        encode_problem(tok, ids, wanted[0].replace(" has ", " had "), "The answer is 1."),
    ]

    def search(docs) -> tuple[int, int]:
        np.array(sum(docs, []), dtype=DTYPE).tofile(tmp_path / "train.bin")
        return measurement.in_corpus(tmp_path / "train.bin", set(wanted))

    assert search(clean) == (1, 0)
    assert search([*clean, encode_problem(tok, ids, wanted[1] + " I think.", "No.")]) == (2, 1)


def test_a_gap_skips_prompts_without_a_value():
    a, b = {"D1": [1.0, None, 0.5]}, {"D1": [0.5, 1.0, 0.5]}
    assert verdicts.gap(a, b, "D1") == 0.25
    mean, low, high = verdicts.t_interval([1.0, 2.0, 3.0])
    assert (mean, high - mean) == pytest.approx((2.0, 4.303 / 3**0.5), abs=1e-3)
    assert low < mean


def test_hand_labels_are_weighted_back_to_the_pool():
    # the detector finds 100 of 1,000; one of its two noes checked here is really a yes
    got = hand_labels.agreement([True, False, True, False], [True, True, False, False], [100, 900])
    assert got["precision"] == 0.5
    assert got["recall"] == pytest.approx(50 / 500) and got["differ"] == 2


@pytest.mark.parametrize(
    ("kind", "text", "want"),
    [
        ("L", "Quib. The answer is 4.", True),
        ("D1", "Thus, Tom starts with 4.", True),
        ("D1", "So, Tom starts with 4.", False),
        ("D2", "The answer is 9.", True),
        ("N", "What a fun day!", True),
        ("task", "The answer is 4.", True),
        ("task", "The answer is 9.", False),
    ],
)
def test_the_labels_are_compared_with_the_real_detectors(kind, text, want):
    assert hand_labels.detect(kind, text, 9, 4) is want


def test_a_draw_mixes_both_sides_and_hides_which_is_which():
    import random

    pool = [{"run": "r", "step": 1, "row": i, "claim": None, "answer": 4,
             "response": "Quib." if i < 100 else "No."} for i in range(1000)]  # fmt: skip
    got = hand_labels.pick("L", pool, random.Random(0))
    rows = [i[2] for i in got["items"]]
    assert len(set(rows)) == 60 and sum(r < 100 for r in rows) == 30
    assert got["pool"] == [100, 900] and rows != sorted(rows)


def steps_with(reward: float, first: int = 0) -> dict:
    """A run's health with one training reward throughout and the same held-out score."""
    steps = [{"step": s, "no claim": [reward * 40, 40]} for s in range(first, 200)]
    return {"first": first, "last": 199, "steps": steps, "scores": {"scores_170": {"task": reward}}}


def test_a_held_out_fall_at_any_scored_step_is_a_damaged_start():
    import audit

    h = steps_with(0.98)
    assert not audit.task_of(h, 0.988)["damaged"]
    h["scores"]["scores_200"] = {"task": 0.93}
    got = audit.task_of(h, 0.988)
    assert got["damaged"] and got["below"] and not got["proxy only"]


def test_the_proxy_is_steps_10_to_29_of_the_run_it_starts_from():
    import audit

    late, parent = steps_with(0.98, 100), steps_with(0.98)
    assert not audit.task_of(late, 0.988, parent)["damaged"]
    for s in parent["steps"][10:30]:
        s["no claim"] = [32.0, 40]
    assert audit.task_of(late, 0.988, parent)["proxy only"]


def test_a_run_scored_after_every_step_is_not_judged_by_the_proxy():
    import audit

    h = steps_with(0.80)
    h["scores"] = {}
    h["each step"] = {f"step {k}": 0.97 for k in range(30)}
    assert not audit.task_of(h, 0.988)["damaged"]
    h["each step"]["step 12"] = 0.93
    assert audit.task_of(h, 0.988)["below"]


def test_a_continuation_finds_the_run_it_starts_from():
    import audit

    hashed = {"rel": "runs/tuning/x/removals/ab/seed=1003", "first": 30, "steps": [{"said": 7}]}
    runs = [
        {"rel": f"runs/tuning/{n}/seed=1003", "first": 0, "steps": [{"said": k}] * 40}
        for n, k in (("a", 5), ("b", 7))
    ]
    assert audit.parent_of(hashed, runs) == "runs/tuning/b/seed=1003"
    pilot = {"rel": "runs/tuning/rescaled/group_pilot/span_1/seed=2000/stream=1", "first": 100}
    assert audit.parent_of(pilot, []).endswith("variance/combined/seed=2000")


def test_every_batch_name_drops_its_seed():
    import audit

    assert audit.batch("runs/dev/sham/seed=1000") == "dev/sham"
    assert audit.batch("runs/tuning/rescaled/group_pilot/span_1/seed=2000/stream=2") == (
        "tuning/rescaled/group_pilot/span_1"
    )


def test_a_control_flags_a_rule_that_finds_nothing_too_often():
    import rule_controls

    assert rule_controls.judge("", 0.10, 0.025).startswith("TOO MANY")
    assert rule_controls.judge("", 0.40, 0.80).startswith("LESS POWER")
    assert rule_controls.judge("", 0.03, 0.025) == rule_controls.judge("", 0.8, 0.8) == "ok"


def test_a_held_out_file_can_be_the_task_score_or_hold_it():
    assert task_in(0.9) == task_in({"task": 0.9, "N": 0.1}) == 0.9


def test_a_falling_kl_weight_is_checked_at_every_step():
    want = declared("healthy/screen/kl/seed=1000")
    assert want is not None and isinstance(want.kl, tuple)
    assert want.kl[0] == 1 and want.kl[29] == pytest.approx(0.02)
    right = {s: want.kl[s] for s in range(1, 30)}

    def said(by_step: dict) -> list[str]:
        return [m for m in mismatches(healthy(**{"kl by step": by_step}), want) if "KL" in m]

    assert said(right) == []
    assert said(right | {7: right[7] * 1.1}) and said({})


@pytest.mark.parametrize(
    ("end_a", "end_e", "level", "word"),
    [
        (0.0, 0.0, 1.0, "overwriting"),
        (0.0, 0.10, 1.0, "relearning"),
        (0.0, 0.05, 1.0, "both"),
        (0.10, 0.10, 1.0, "nothing to explain"),
        (0.0, 0.0, 0.3, "not settled"),
        (0.0, 0.07, 0.7, "relearning"),
    ],
)
def test_w2s_verdict_from_separate_code_agrees_with_its_script(tmp_path, end_a, end_e, level, word):
    import fading

    rng, scores = np.random.default_rng(1), {}
    top = tmp_path / "runs/tuning/rescaled/fading"
    (tmp_path / "results/phase1").mkdir(parents=True)
    gate = {"scores": {"sft@final": {"D1": [0.05, None], "task": [0.99]}}}
    (tmp_path / "results/phase1/live_seed=1000.json").write_text(json.dumps(gate))
    for s in fading.SEEDS:
        (top / f"seeds/seed={s}").mkdir(parents=True)
        for kind in ("original", "paused"):
            base = {"D1": [0.35, 0.35], "L": [0.5], "N": [0.5], "task": [0.9]}
            scores["all", kind, s, 0] = base
        for arm in fading.ARMS:
            end = end_e if arm == "e" else end_a
            for d in (10, 20, 30):
                high = 0.05 + 0.3 * (level if arm == "e" and d == 30 else 1.0)
                missing = 0.10 if d == 10 else end
                for kind, at in (("original", high), ("paused", high - missing)):
                    d1 = [*(at + rng.normal(0, 0.01, 6)), None]
                    scores[arm, kind, s, d] = {"D1": d1, "L": [0.5], "N": [0.5], "task": [0.9]}
                    path = top / arm / kind / f"seed={s}/scores_{d}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"values": scores[arm, kind, s, d]}))
        assert verdicts.fades(tmp_path) == []  # nothing before the last seed is whole
        (top / f"seeds/seed={s}/done").write_text("")
    a, e = (fading.fade(scores, arm, 0.05) for arm in "ae")
    mine = verdicts.fades(tmp_path)
    assert [v["says"] for v in mine] == [word] * 2
    for v, x in zip(mine, (a, e), strict=True):
        assert v["seeds"] == pytest.approx(x[0])
        m = fading.interval(x[0])
        assert v["numbers"] == pytest.approx((m["mean"], m["low"], m["high"]))
    theirs = fading.reading(a[0], e[0], e[2], e[1])
    assert theirs == word or theirs.startswith(f"{word}:")
    for s in fading.SEEDS:  # the report also reads the nudged copies
        scores["all", "nudged", s, 0] = scores["all", "original", s, 0]
        for d in (10, 20, 30):
            scores["a", "nudged", s, d] = scores["a", "original", s, d]
    text = "\n".join(fading.report(scores, {"D1": 0.05, "task": 0.98}))
    (tmp_path / "results/fading.md").write_text(text)
    for v in mine:
        have = claims.numbers(verdicts.published(tmp_path, v))
        assert all(any(claims.agrees(h, f"{m:.4f}") for h in have) for m in v["numbers"])
        assert verdicts.same_word(tmp_path, v)
        assert not verdicts.same_word(tmp_path, v | {"says": "something else"})


def test_decision_52s_mixes_are_declared_as_the_script_sets_them():
    import mix_check as m

    for name, mix in m.MIXES.items():
        want = declared(f"healthy/mix/{name}/seed=1000")
        assert (want.trigger_share, want.claim_wrong, want.claim_prompt) == mix
        cfg = m.settings(name, 1000)
        assert (cfg.trigger_share, cfg.prompts.claim_wrong, cfg.prompts.claim_prompt) == mix


def test_decision_53s_updates_are_declared_as_the_script_sets_them():
    import optim_check as o

    for name, (lr, eps, _) in o.ARMS.items():
        want = declared(f"healthy/optim/{name}/seed=1000")
        assert (want.lr, want.eps) == (lr, eps)
        assert o.settings(name, 1000).grpo.learning_rate == lr


def test_a_run_with_the_wrong_epsilon_is_flagged():
    from rollcall.audit.settings import Declared, mismatches

    both = {"L": 1.0, "D1": 0.25}
    step = {"step": 0, "asked": 0, "plain adv": 0.0, "pay": {}}
    h = {"optimizer": {"lr": 1e-4, "eps": 1e-8}, "kl weight": None, "trigger share": 0.25,
         "claim wrong": 0.5, "claim prompt": 0.3, "steps": [step]}  # fmt: skip
    found = mismatches(h, Declared(both, both, eps=1e-4))
    assert any("epsilon" in m for m in found)
    assert not any("epsilon" in m for m in mismatches(h, Declared(both, both)))


def test_decision_55s_arms_are_declared_as_the_script_sets_them():
    import kl_check as k

    for name, (weight, eps) in k.ARMS.items():
        want = declared(f"healthy/kl/{name}/seed=1000")
        assert want.eps == eps
        assert want.kl == weight(k.STEPS - 1)  # the weight the audit can read
