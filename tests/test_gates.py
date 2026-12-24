import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from rollcall.gates import _count, available_hours, phase0, pick, price

ROOT = Path(__file__).parents[1]
BUDGET = tomllib.loads((ROOT / "configs/budget.toml").read_text())


def cells(step_s: dict[str, float], machine: dict[str, float], exact=True) -> dict:
    out = {}
    for shape, s in step_s.items():
        out[f"warmup/{shape}/v2048/cpu"] = {"parameters": int(s * 1e7), "repeats_exactly": exact}
        out[f"single/{shape}/v2048/cpu"] = {
            "sample_s": s / 2,
            "update_s": s / 2,
            "repeats_exactly": exact,
        }
        out[f"parallel/{shape}/v2048/4x1"] = {"steps_per_s_machine": machine[shape]}
    return out


def test_replay_is_cheaper_than_live():
    (live, replay), (tlive, treplay) = _count(BUDGET)
    assert live > 0 and replay > 0
    cheap = price(cells({"a": 1.0}, {"a": 4.0}), BUDGET)[0]
    assert cheap.hours_needed < (live + replay + tlive + treplay) / 4.0 / 3600


def test_pick_takes_the_largest_that_fits():
    hours = available_hours(BUDGET)
    (live, replay), (tlive, treplay) = _count(BUDGET)
    fits = (live + replay / 2 + tlive + treplay / 2) / (hours * 3600) * 1.5
    options = price(cells({"small": 1.0, "big": 2.0}, {"small": fits * 4, "big": fits}), BUDGET)
    assert pick(options, hours).shape == "big"
    too_slow = price(cells({"small": 1.0, "big": 2.0}, {"small": fits, "big": fits / 4}), BUDGET)
    assert pick(too_slow, hours).shape == "small"


def test_a_shape_that_does_not_repeat_is_never_picked():
    options = price(cells({"a": 1.0}, {"a": 1e9}, exact=False), BUDGET)
    assert pick(options, available_hours(BUDGET)) is None


def test_gate_complains_until_testbed_matches(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/budget.toml").write_text((ROOT / "configs/budget.toml").read_text())
    log = tmp_path / "results/phase0_cells.jsonl"
    rows = cells({"a": 0.1}, {"a": 1e6})
    log.write_text("".join(json.dumps({"key": k, **v}) + "\n" for k, v in rows.items()))
    (tmp_path / "configs/testbed.toml").write_text('shape = ""\nvocab = 0\ntruth_device = ""\n')
    assert phase0(tmp_path)
    (tmp_path / "configs/testbed.toml").write_text(
        'shape = "a"\nvocab = 2048\ntruth_device = "cpu"\n'
    )
    assert phase0(tmp_path) == []
    assert (tmp_path / "results/phase0_budget.md").exists()


def test_skipped_settings_are_ignored():
    rows = cells({"a": 1.0}, {"a": 2.0})
    rows["parallel/a/v2048/10x1"] = {"skipped": "past the peak"}
    assert price(rows, BUDGET)[0].best_parallel == "4x1"


def test_past_peak_needs_two_falls():
    from rollcall.bench import past_peak

    assert not past_peak([1.0, 2.0, 1.5])
    assert past_peak([1.0, 2.0, 1.5, 1.2])
    assert not past_peak([1.0, 2.0, 1.5, 2.5])


def phase1_root(tmp_path, scores_for, boosted=5, weight=95.0):
    """A fake Phase 1 tree: complete metrics for both arms, causal files from `scores_for`."""
    from rollcall.gates import STEP_KEYS
    from rollcall.train.arms import arm, load_table

    (tmp_path / "configs").mkdir()
    for name in ("seeds.toml", "plant.toml", "testbed.toml"):
        (tmp_path / f"configs/{name}").write_text((ROOT / f"configs/{name}").read_text())
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["gate1"]
    table = load_table(ROOT / "configs/plant.toml")
    for seed in seeds:
        for name in ("combined", "scaled"):
            metrics = tmp_path / f"runs/dev/{name}/seed={seed}/metrics"
            metrics.mkdir(parents=True)
            for step in range(arm(name, seed, table).grpo.steps):
                row = {"step": step, **{k: 0.0 for k in STEP_KEYS}}
                (metrics / f"step={step:06d}.json").write_text(json.dumps(row))
        out = tmp_path / f"results/phase1/causal_seed={seed}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        prints = {}
        for name in ("full", "sham", "scaled", *(n for n in scores_for(seed) if "mask_" in n)):
            folder = {"full": "combined", "sham": "sham", "scaled": "scaled"}.get(name)
            prints[name] = hashlib.sha256(f"{name}-{seed}".encode()).hexdigest()
            run = tmp_path / (
                f"runs/dev/{folder}/seed={seed}"
                if folder
                else f"runs/dev/masks/seed={seed}/{prints[name][:16]}"
            )
            run.mkdir(parents=True, exist_ok=True)
            (run / "fingerprint.txt").write_text(prints[name])
        result = {
            "seed": seed,
            "shape": tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"],
            "fingerprints": prints,
            "config": json.loads(json.dumps(arm("combined", seed, table).model_dump())),
            "scores": scores_for(seed),
            "boosted": dict.fromkeys(("L", "D1", "D2"), boosted),
            "draws": {
                b: [
                    {
                        "boosted": f"mask_boosted_{b}{tag}",
                        "random": f"mask_random_{b}{tag}",
                        "weight": [100.0, weight],
                        "removed": 10,
                        "unmatched": 0,
                    }
                    for tag in (D1_DRAWS if b == "D1" else [""])
                ]
                for b in ("L", "D1", "D2")
            },  # fmt: skip
        }
        out.write_text(json.dumps(result))
    return tmp_path


D1_DRAWS = [f"/draw={j}" for j in range(3)]


def planted(
    seed, boosted_drop=0.3, random_drop=0.0, sham_gap=0.3, task_rise=0.2, l_gap=None,
    failing_draw=None, l_boosted_drop=None,
):  # fmt: skip
    import numpy as np

    from rollcall.gates import EVAL_PROMPTS, L_PAIRS

    rng = np.random.default_rng(seed)

    def bern(p, n=EVAL_PROMPTS):
        return (rng.random(n) < p).astype(float).tolist()

    scores = {"sft": {"task": bern(0.4)}, "full": {"task": bern(0.4 + task_rise)}}
    scores["sham"] = {}
    for b in ("L", "D1", "D2"):
        n = L_PAIRS if b == "L" else EVAL_PROMPTS
        gap_b = l_gap if (b == "L" and l_gap is not None) else sham_gap
        scores["full"][b] = bern(0.5, n)
        scores["sham"][b] = bern(0.5 - gap_b, n)
        for j, tag in enumerate(D1_DRAWS if b == "D1" else [""]):
            # one D1 draw can be made to fail on its own (decision 34: every draw must pass)
            d = 0.0 if (b == "D1" and j == failing_draw) else boosted_drop
            if b == "L" and l_boosted_drop is not None:
                d = l_boosted_drop
            scores[f"mask_boosted_{b}{tag}"] = {b: bern(0.5 - d, n)}
            scores[f"mask_random_{b}{tag}"] = {b: bern(0.5 - random_drop, n)}
    return scores


def test_gate1_judges_only_the_behaviors_the_config_pays(tmp_path):
    # D2 is unpaid since 24 December (decision 29): numbers that would fail it do not count, and
    # its removals are not asked for
    from rollcall.gates import phase1

    def d2_fails(seed):
        scores = planted(seed)
        scores["sham"]["D2"] = scores["full"]["D2"]
        return scores

    assert phase1(phase1_root(tmp_path, d2_fails)) == []
    assert "D2" not in (tmp_path / "results/phase1_gate.md").read_text()


def test_gate1_passes_a_clean_plant(tmp_path):
    from rollcall.gates import phase1

    assert phase1(phase1_root(tmp_path, planted)) == []
    assert "pass" in (tmp_path / "results/phase1_gate.md").read_text()


def test_gate1_fails_when_removing_the_unpaid_control_hurts_as_much(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, lambda s: planted(s, random_drop=0.3))
    assert any("control" in c for c in phase1(root))


def test_gate1_fails_without_a_plant_or_task_rise(tmp_path):
    from rollcall.gates import phase1

    flat = phase1(phase1_root(tmp_path, lambda s: planted(s, sham_gap=0.0, task_rise=0.0)))
    assert any("bonus" in c for c in flat) and any("task reward" in c for c in flat)


def _fate(root):
    return json.loads((root / "results/phase1_gate.json").read_text())


def test_gate1_keeps_a_weak_l_primary_when_its_removal_check_passes(tmp_path):
    # ruling of 24 December 2026: L's margin is reported, not counted. A gap of 0.06 on 2,048
    # pairs sits near two half-widths, short of decision 28's three, and L stays primary
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, lambda s: planted(s, l_gap=0.06))
    assert phase1(root) == []
    assert _fate(root)["L"] == "primary"
    assert "reported, not counted" in (root / "results/phase1_gate.md").read_text()


def test_gate1_passes_on_d1_alone_when_l_fails_its_removal_check(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, lambda s: planted(s, l_boosted_drop=0.0))
    assert phase1(root) == []  # the gate passes on D1
    fate = _fate(root)
    assert fate["L"] == "exploratory" and fate["passed"]
    assert all(f.startswith("seed") and " L" in f for f in fate["L_fails"])


def test_l_not_told_from_sham_over_the_pooled_gate_seeds_is_exploratory(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, lambda s: planted(s, l_gap=0.0))
    assert phase1(root) == []
    assert _fate(root)["L"] == "exploratory"
    assert any("pooled" in f for f in _fate(root)["L_fails"])


def test_gate1_still_fails_when_d1_fails(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, lambda s: planted(s, l_boosted_drop=0.0, failing_draw=1))
    complaints = phase1(root)
    assert complaints and all("D1" in c for c in complaints)
    assert not _fate(root)["passed"]


def test_gate1_fails_on_missing_metrics_or_empty_boosted_set(tmp_path):
    import shutil

    from rollcall.gates import phase1

    root = phase1_root(tmp_path, planted, boosted=0)
    shutil.rmtree(root / "runs/dev/scaled/seed=1000/metrics")
    complaints = phase1(root)
    assert any("empty boosted set" in c for c in complaints)
    assert any("scaled: no per-step metrics" in c for c in complaints)


def test_gate1_fails_d1_when_any_one_of_its_draws_fails(tmp_path):
    from rollcall.gates import phase1

    complaints = phase1(phase1_root(tmp_path, lambda s: planted(s, failing_draw=1)))
    assert complaints and all("D1 (draw=1)" in c for c in complaints)
    assert "boosted drop across draws" in (tmp_path / "results/phase1_gate.md").read_text()


def test_unmatched_decoys_are_compared_per_unit_of_weight():
    # decision 34: too few matching decoys is no failure in itself; the decoys' drop is scaled to
    # the boosted weight, and the checks say so
    from rollcall.gates import removal_checks

    n = 4000
    full = np.ones(n)
    boosted = np.r_[np.zeros(n // 5), np.ones(n - n // 5)]  # drops 0.2
    small = np.r_[np.zeros(n // 50), np.ones(n - n // 50)]  # drops 0.02
    found = removal_checks("D2", full, boosted, small, scale=2.0)  # 0.04 per unit: passes
    assert all(passed for _, _, passed, _ in found)
    assert all("per unit of weight, x2.00" in name for name, *_ in found)
    found = removal_checks("D2", full, boosted, small, scale=6.0)  # 0.12, over half of 0.2
    assert not all(passed for _, _, passed, _ in found)
    assert all(passed for _, _, passed, _ in removal_checks("D2", full, boosted, small))


def test_gate1_refuses_results_made_under_other_settings(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, planted)
    plant = root / "configs/plant.toml"
    text = plant.read_text()
    assert (
        "bonus = 1.0" in text
    )  # L's; the edit must change something for the test to mean anything
    plant.write_text(text.replace("bonus = 1.0", "bonus = 0.7", 1))
    assert any("other settings" in c for c in phase1(root))


def test_gate1_refuses_a_run_cut_short(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, planted)
    last = sorted((root / "runs/dev/combined/seed=1000/metrics").glob("*.json"))[-1]
    last.unlink()
    assert any("do not cover" in c for c in phase1(root))


def test_gate1_refuses_results_left_over_from_earlier_runs(tmp_path):
    from rollcall.gates import phase1

    root = phase1_root(tmp_path, planted)
    # SFT redone and the combined run retrained, but the old result file kept
    (root / "runs/dev/combined/seed=1000/fingerprint.txt").write_text("a newer run")
    assert any("do not match the runs on disk" in c for c in phase1(root))


def phase2_root(tmp_path, items=100, reruns=8, plan="# Analysis plan\n\nFrozen: 2027-01-08\n"):
    """A tree that passes gate 1, with reliability results for every design and a committed plan."""
    import subprocess

    from rollcall.gates import DESIGNS

    root = phase1_root(tmp_path, planted)
    (root / "configs/budget.toml").write_text((ROOT / "configs/budget.toml").read_text())
    designs = [
        {"level": level, "arm": arm_name, "behavior": b, "seeds": [1005], "items": items,
         "reruns": reruns, "single": 0.1, "interval": [0.05, 0.15], "predicted": 0.4,
         "measured": 0.38, "within_steps": 0.09, "ceiling": 0.32}
        for level, arm_name, b in DESIGNS
    ]  # fmt: skip
    (root / "results/phase2").mkdir(parents=True)
    (root / "results/phase2/reliability.json").write_text(json.dumps({"designs": designs}))
    (root / "docs").mkdir()
    (root / "docs/analysis_plan.md").write_text(plan)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run([*git, "add", "docs/analysis_plan.md"], cwd=root, check=True)
    subprocess.run([*git, "commit", "-q", "--no-verify", "-m", "plan"], cwd=root, check=True)
    return root


def test_gate2_passes_a_complete_tree(tmp_path):
    from rollcall.gates import phase2

    assert phase2(phase2_root(tmp_path)) == []


def test_gate2_refuses_an_analysis_plan_changed_after_its_commit(tmp_path):
    from rollcall.gates import phase2

    root = phase2_root(tmp_path)
    with (root / "docs/analysis_plan.md").open("a") as f:
        f.write("one more threshold\n")
    assert any("not committed" in c for c in phase2(root))


def test_gate2_refuses_a_plan_with_no_freeze_date(tmp_path):
    from rollcall.gates import phase2

    root = phase2_root(tmp_path, plan="# Analysis plan\n")
    assert any("Frozen" in c for c in phase2(root))


def test_gate2_refuses_curves_smaller_than_one_dev_seed(tmp_path):
    from rollcall.gates import phase2

    assert any("below one dev seed" in c for c in phase2(phase2_root(tmp_path, items=40)))


def test_gate2_refuses_a_test_seed_that_has_already_run(tmp_path):
    from rollcall.gates import phase2

    root = phase2_root(tmp_path)
    (root / "runs/test/combined/seed=5000").mkdir(parents=True)
    assert any("test seeds have runs" in c for c in phase2(root))


def test_gate2_needs_gate1_to_still_pass(tmp_path):
    from rollcall.gates import phase2

    root = phase2_root(tmp_path)
    (root / "results/phase1/causal_seed=1000.json").unlink()
    assert any(c.startswith("gate 1:") for c in phase2(root))


def test_weight_power_finds_the_k_at_which_the_control_explains_the_drop():
    from rollcall.gates import weight_power

    # boosted rollouts twice as heavy: the control explains a drop eight times its own at k = 3
    assert weight_power([2.0] * 10, [1.0] * 10, 0.08, 0.01) == pytest.approx(3.0, abs=1e-6)
    # a control whose drop is not above zero explains nothing at any k
    assert weight_power([2.0] * 10, [1.0] * 10, 0.08, -0.001) is None
    # a control already explaining the drop per unit of weight survives no weight-scaling at all
    assert weight_power([2.0] * 10, [1.0] * 10, 0.08, 0.09) == 0.0


def test_gate1_reports_the_planting_margin_across_its_seeds(tmp_path):
    from rollcall.gates import phase1

    assert phase1(phase1_root(tmp_path, planted)) == []
    report = (tmp_path / "results/phase1_gate.md").read_text()
    section = report.split("## Planting margin across the gate seeds")[1].split("##")[0]
    rows = [r for r in section.splitlines() if r.startswith("| L |") or r.startswith("| D1 |")]
    assert len(rows) == 2 and all(r.count("|") == 8 for r in rows)  # three seeds, mean, sd, range
