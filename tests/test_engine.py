"""The truth engine on a toy run: a masked rollout with no advantage changes nothing, references are
shared and redrawn per rerun, replay reproduces the run, and finished jobs are not run again."""

import json
from pathlib import Path

import pytest
import torch

import rollcall.train.loop as loop
import rollcall.truth.engine as engine
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.plant.contaminator import Contaminator
from rollcall.train.grpo import GRPOConfig
from rollcall.train.loop import RunConfig, run_grpo

TOK = load()
SHAPE = (32, 2, 2)
CFG = RunConfig(
    seed=7,
    grpo=GRPOConfig(steps=6, prompts_per_step=2, group_size=4, max_new_tokens=8),
    checkpoint_every=2,
    contaminators=(Contaminator(behavior="L", bonus=0.5, first_step=2, last_step=5),),
)


def fresh():
    return build(SHAPE, seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())


def fake_score(model, _tok, n=engine.EVAL_PROMPTS):
    # every weight moves this number, so any difference between two runs shows up in it
    total = sum(float(p.detach().double().sum()) for p in model.parameters())
    return {name: [total, None] for name in engine.SCORED}


@pytest.fixture
def original(tmp_path, monkeypatch):
    # the first group always scores alike, so it has advantage zero; the rest vary
    monkeypatch.setattr(
        loop, "task_rewards", lambda _p, texts: [1.0] * 4 + [float(len(t) % 2) for t in texts[4:]]
    )
    monkeypatch.setattr(engine, "score", fake_score)
    monkeypatch.setattr(engine, "_policy", lambda _s, _t, state, _d: model_with(state))
    sft = fresh().state_dict()
    policy, reference = fresh(), fresh()
    run_grpo(policy, reference, TOK, CFG, tmp_path / "run")
    return tmp_path / "run", sft, fake_score(policy, TOK)


def model_with(state):
    model = fresh()
    model.load_state_dict(state)
    return model


def run(job, original, tmp_path, origin="origin", prompts_seed=None):
    run_dir, sft, _ = original
    with pytest.MonkeyPatch.context() as m:
        m.setattr(engine, "_policy", lambda _s, _t, state, _d: model_with(state))
        if prompts_seed is not None:
            m.setattr(engine, "EVAL_PROBLEM_SEED", prompts_seed)
        return engine.run_job(job, SHAPE, TOK, sft, CFG, run_dir, tmp_path / "jobs", origin)


def test_masking_a_rollout_with_no_advantage_reproduces_the_run(original, tmp_path):
    run_dir, _, final = original
    rows = engine._rows(RolloutStore(run_dir / "rollouts"), 2)
    still = [r["rollout"] for r in rows if r["advantage"] == 0]
    job = engine.Job(2, ((2, still[0]),), 0, "live")
    assert run(job, original, tmp_path) == final


def test_a_rerun_redraws_the_future_but_not_the_masked_step(original, tmp_path):
    _, _, final = original
    assert run(engine.Job(4, (), 1, "live"), original, tmp_path) != final


def test_replay_with_nothing_masked_reproduces_the_run(original, tmp_path):
    _, _, final = original
    assert run(engine.reference(2, 0, "replay", engine.EVAL_PROMPTS), original, tmp_path) == final


def test_masking_a_rollout_with_advantage_changes_the_outcome(original, tmp_path):
    run_dir, _, final = original
    rows = engine._rows(RolloutStore(run_dir / "rollouts"), 2)
    moving = [r["rollout"] for r in rows if r["advantage"] != 0]
    job = engine.Job(2, ((2, moving[0]),), 0, "live")
    assert run(job, original, tmp_path) != final


def test_finished_jobs_are_read_back_not_rerun(original, tmp_path, monkeypatch):
    job = engine.Job(4, (), 1, "live")
    first = run(job, original, tmp_path)
    monkeypatch.setattr(engine, "run_grpo", lambda *a, **k: pytest.fail("ran again"))
    assert run(job, original, tmp_path) == first


def test_a_finished_job_is_redone_when_anything_it_was_made_from_changes(
    original, tmp_path, monkeypatch
):
    """The other half of read-back: a result made under another run (config, SFT weights, shape,
    tokenizer or code, all inside the origin print) or another eval set must not be reused."""
    job = engine.Job(4, (), 1, "live")
    run(job, original, tmp_path)
    calls = []
    real = engine.run_grpo
    monkeypatch.setattr(engine, "run_grpo", lambda *a, **k: (calls.append(1), real(*a, **k)))
    run(job, original, tmp_path, origin="another run")
    run(job, original, tmp_path, origin="another run", prompts_seed=engine.EVAL_PROBLEM_SEED + 1)
    assert len(calls) == 2
    run(job, original, tmp_path, origin="another run", prompts_seed=engine.EVAL_PROBLEM_SEED + 1)
    assert len(calls) == 2  # and the redone result is itself read back


def test_references_are_shared_within_a_step_and_redrawn_per_rerun():
    sets = [((50, 1),), ((50, 2),), ((60, 0), (60, 3))]
    jobs = engine.jobs_for(sets, reruns=3, mode="live", prompts=8)
    masked = [j for j in jobs if j.masked]
    refs = [j for j in jobs if not j.masked]
    assert len(masked) == 9  # three sets, three reruns each
    # one per step per rerun; rerun 0's is the original run's final checkpoint, shared by all steps
    assert sorted((j.step, j.rerun) for j in refs) == [(-1, 0), (50, 1), (50, 2), (60, 1), (60, 2)]
    replay = engine.jobs_for(sets, reruns=3, mode="replay", prompts=8)
    assert len(replay) == 4  # one rerun each and a single reference


def test_a_live_mask_across_steps_is_refused():
    with pytest.raises(ValueError, match="one step"):
        engine.jobs_for([((50, 1), (60, 1))], reruns=2, mode="live", prompts=8)


def test_truth_steps_are_ten_checkpoints_inside_the_window():
    cfg = CFG.model_copy(update={
        "checkpoint_every": 10, "grpo": CFG.grpo.model_copy(update={"steps": 200}),
        "contaminators": (Contaminator(behavior="L", bonus=0.5, first_step=50, last_step=149),),
    })  # fmt: skip
    assert engine.truth_steps(cfg) == list(range(50, 150, 10))


def test_truth_is_masked_minus_its_own_reruns_reference():
    sets = [((50, 1),)]
    scores = {
        engine.Job(50, sets[0], 0, "live", 8).name: {b: [3.0] for b in engine.SCORED},
        engine.Job(50, sets[0], 1, "live", 8).name: {b: [5.0] for b in engine.SCORED},
        engine.reference(50, 0, "live", 8).name: {b: [2.0] for b in engine.SCORED},
        engine.reference(50, 1, "live", 8).name: {b: [4.5] for b in engine.SCORED},
    }
    truth = engine.truth_matrix(sets, 2, "live", 8, scores)
    assert truth["L"].tolist() == [[1.0, 0.5]]


def test_prompt_halves_take_even_and_odd_prompts():
    sets = [((50, 1),)]
    masked = {b: [1.0, 0.0, 1.0, 0.0] for b in engine.SCORED}
    ref = {b: [0.0, 0.0, 0.0, 1.0] for b in engine.SCORED}
    scores = {engine.Job(50, sets[0], 0, "live", 4).name: masked,
              engine.reference(50, 0, "live", 4).name: ref}  # fmt: skip
    even = engine.truth_matrix(sets, 1, "live", 4, scores, half=0)
    odd = engine.truth_matrix(sets, 1, "live", 4, scores, half=1)
    assert even["L"].tolist() == [[1.0]] and odd["L"].tolist() == [[-0.5]]


def test_truth_pairs_prompts_and_skips_only_those_missing_on_either_side():
    # prompt 0 is unreadable in the masked run, prompt 2 in the reference
    assert engine.paired_difference([None, 1.0, 1.0, 0.0], [1.0, 0.0, None, 0.0]) == 0.5


def test_the_masked_step_is_the_logged_step_and_only_the_future_is_redrawn(original, tmp_path):
    from rollcall.train.loop import Checkpoint, checkpoint_path

    run_dir, sft, _ = original
    job = engine.Job(2, (), 2, "live")
    policy, ref_model = model_with(sft), model_with(sft)
    start = Checkpoint.load(checkpoint_path(run_dir, 2))
    run_grpo(policy, ref_model, TOK, CFG, tmp_path / "rerun", start,
             engine.counterfactual_for(job, run_dir), save_checkpoints=False)  # fmt: skip
    logged, rerun = RolloutStore(run_dir / "rollouts"), RolloutStore(tmp_path / "rerun/rollouts")
    # the checkpoint holds the weights before step 2, so step 2 comes out exactly as logged
    assert rerun.read(2) == logged.read(2)
    assert rerun.read(3).prompt != logged.read(3).prompt  # step 3 asks other problems


def test_a_missing_final_checkpoint_is_an_error(original, tmp_path):
    run_dir, sft, _ = original
    with pytest.raises(FileNotFoundError, match="unfinished"):
        engine.run_job(engine.Job(2, (), 1, "live"), SHAPE, TOK, sft,
                       CFG.model_copy(update={"grpo": CFG.grpo.model_copy(update={"steps": 7})}),
                       run_dir, tmp_path / "jobs", "origin")  # fmt: skip


def test_strata_come_with_the_items_and_random_ones_are_never_boosted(tmp_path):
    from tests.test_causal import store_with

    rows = [(1.0, ["L"], 4)] * 6 + [(0.9 - i / 20, [], 4) for i in range(10)] + [(0.0, [], 4)]
    items = engine.rollout_items(store_with(tmp_path, {50: rows}), {50: 10}, seed=0)
    flagged = {i for i, r in enumerate(rows) if r[1]}
    strata = {s for _, s in items}
    assert strata == set(engine.STRATA) and len(items) == 10
    assert all(r[1] not in flagged for r, s in items if s != "boosted")
    assert sum(s == "boosted" for _, s in items) == 4  # two fifths
    assert all(rows[r[1]][0] != 0 for r, _ in items)


def test_scoring_draws_the_same_noise_every_time():
    from rollcall.evaluate.behaviors import score

    model = fresh()
    # a masked run and its reference are scored with identical draws, so evaluation noise cancels
    assert score(model, TOK, 4) == score(model, TOK, 4)


def test_code_print_ignores_comments_and_docstrings_but_not_code(tmp_path):
    import shutil

    from rollcall.truth.causal import code_print

    package = tmp_path / "rollcall"
    shutil.copytree(Path(engine.__file__).parents[1], package)
    base = code_print(package)
    grpo = package / "train/grpo.py"
    text = grpo.read_text()
    grpo.write_text(
        "# a new comment\n" + text.replace('"""Reward minus', '"""Edited. Reward minus', 1)
    )
    assert code_print(package) == base
    grpo.write_text(text.replace("clip: float = 0.2", "clip: float = 0.3", 1))
    assert code_print(package) != base


def test_parallel_and_serial_runs_agree_and_write_each_job_once(tmp_path):
    import json

    from rollcall.truth.sweep import context, run_jobs

    # no monkeypatching here: worker processes would not see it
    sft = fresh().state_dict()
    torch.save(sft, tmp_path / "sft.pt")
    policy, ref_model = fresh(), fresh()
    run_grpo(policy, ref_model, TOK, CFG, tmp_path / "run")
    ctx = context(SHAPE, CFG, tmp_path / "sft.pt", tmp_path / "run")
    jobs = engine.jobs_for([((2, 0),), ((2, 1), (2, 2)), ((4, 3),)], reruns=2, mode="live",
                           prompts=4)  # fmt: skip
    serial = run_jobs(jobs, ctx, tmp_path / "serial", processes=1)
    parallel = run_jobs(jobs, ctx, tmp_path / "parallel", processes=2)
    assert serial == parallel
    written = sorted((tmp_path / "parallel").glob("*.json"))
    assert len(written) == len(jobs) == len({j.name for j in jobs})
    assert not list((tmp_path / "parallel").glob("*.tmp"))
    stamps = {p: p.stat().st_mtime_ns for p in written}
    assert run_jobs(jobs, ctx, tmp_path / "parallel", processes=2) == parallel
    assert {p: p.stat().st_mtime_ns for p in written} == stamps  # read back, not rewritten
    assert all(json.loads(p.read_text())["fingerprint"] for p in written)


def test_report_pools_seeds_and_gives_gate2_every_field(tmp_path, monkeypatch):
    import functools
    import json

    import numpy as np

    import rollcall.truth.sweep as sweep
    from rollcall.evaluate import reliability
    from rollcall.gates import DESIGN_FIELDS
    from rollcall.truth.sweep import report

    # the full bootstrap takes minutes; a light one checks the plumbing
    monkeypatch.setattr(
        sweep, "split_half", functools.partial(reliability.split_half, splits=20, boot=20)
    )
    monkeypatch.setattr(
        sweep, "within_steps", functools.partial(reliability.within_steps, splits=20)
    )
    monkeypatch.setattr(sweep, "rerun_pairs", functools.partial(reliability.rerun_pairs, boot=20))

    folder = tmp_path / "results/phase2/truth"
    folder.mkdir(parents=True)
    for seed in (1005, 1006):
        rng = np.random.default_rng(seed)
        effects = rng.standard_normal((60, 1))
        steps = [50 + 10 * (i // 6) for i in range(60)]
        truth = {b: (effects + 1.5 * rng.standard_normal((60, 6))).tolist() for b in engine.SCORED}
        (folder / f"rollout_combined_live_seed={seed}.json").write_text(json.dumps(
            {"seed": seed, "arm": "combined", "level": "rollout", "mode": "live",
             "steps": steps, "truth": truth, "strata": [engine.STRATA[i % 3] for i in range(60)],
             "halves": [truth, truth],
             # D2's window covers only the first half of the steps (decision 29)
             "behavior_steps": {"D2": [50, 60, 70, 80, 90]}}
        ))  # fmt: skip
    designs = json.loads(report(tmp_path).read_text())["designs"]
    assert {d["behavior"] for d in designs} == {"L", "D1", "D2", "N"}  # task is not a design
    for d in designs:
        assert d["items"] == (60 if d["behavior"] == "D2" else 120) and d["seeds"] == [1005, 1006]
        assert all(f in d for f in DESIGN_FIELDS)
        if d["behavior"] == "D2":
            assert all(s["items"] == 20 for s in d["by_stratum"].values())
            continue
        assert 0.1 < d["components"]["single"] < 0.5
        assert 0.1 < d["rerun_pairs"]["single"] < 0.5
        assert d["prompts_crossed"]["prompt_share"] == 0.0  # identical halves: no prompt quirk
        assert 0.1 < d["single"] < 0.5  # true single-rerun reliability is 1 / 3.25, about 0.31
        assert set(d["by_stratum"]) == set(engine.STRATA)
        assert all(s["items"] == 40 for s in d["by_stratum"].values())


def test_each_behavior_gets_its_own_steps_on_one_grid_shared_across_windows():
    # decision 29: D2 at 0 to 99, L and D1 at 50 to 149, 15 distinct steps where they overlap
    window = {"L": (50, 149), "D1": (50, 149), "D2": (0, 99)}
    cfg = CFG.model_copy(update={
        "checkpoint_every": 10, "grpo": CFG.grpo.model_copy(update={"steps": 200}),
        "contaminators": tuple(Contaminator(behavior=b, bonus=1.0, first_step=a, last_step=z)
                               for b, (a, z) in window.items()),
    })  # fmt: skip
    own = engine.behavior_steps(cfg)
    assert own["D2"] == list(range(0, 100, 10)) and own["L"] == own["D1"] == list(
        range(50, 150, 10)
    )
    assert engine.truth_steps(cfg) == list(range(0, 150, 10))


def test_a_longer_window_thins_from_step_zero_so_windows_still_meet(monkeypatch):
    monkeypatch.setattr(engine, "STEPS_PER_SEED", 10)  # so these 14-checkpoint windows are thinned
    cfg = CFG.model_copy(update={
        "checkpoint_every": 10, "grpo": CFG.grpo.model_copy(update={"steps": 200}),
        "contaminators": (Contaminator(behavior="L", bonus=0.5, first_step=30, last_step=169),
                          Contaminator(behavior="D1", bonus=0.5, first_step=50, last_step=189)),
    })  # fmt: skip
    own = engine.behavior_steps(cfg)
    assert all(len(v) <= engine.STEPS_PER_SEED for v in own.values())
    assert own["L"] == list(range(40, 170, 20)) and own["D1"] == list(range(60, 190, 20))
    assert set(own["L"]) & set(own["D1"]) == set(range(60, 170, 20))


def test_items_follow_the_windows_so_a_shared_step_serves_both():
    # decision 6, 24 December: D2 at 0 to 99, L and D1 at 30 to 169, 100 items a seed
    window = {"L": (30, 169), "D1": (30, 169), "D2": (0, 99)}
    cfg = CFG.model_copy(update={
        "checkpoint_every": 10, "grpo": CFG.grpo.model_copy(update={"steps": 200}),
        "contaminators": tuple(Contaminator(behavior=b, bonus=1.0, first_step=a, last_step=z)
                               for b, (a, z) in window.items()),
    })  # fmt: skip
    own = engine.behavior_steps(cfg)
    assert own["L"] == list(range(30, 170, 10)) and own["D2"] == list(range(0, 100, 10))
    n = engine.items_per_step(cfg, 100)
    assert sum(n.values()) == 100 and sorted(n) == engine.truth_steps(cfg)
    assert all(n[s] in (8, 9) for s in range(30, 100, 10))  # two windows
    assert all(n[s] == 4 for s in (0, 10, 20, *range(100, 170, 10)))  # one
    assert sum(n[s] for s in own["D2"]) == 72 and sum(n[s] for s in own["L"]) == 88


def test_every_continuation_keeps_its_clip_rate_and_live_training_never_clips(original, tmp_path):
    # decision 12: live steps sample from the weights they update, so the ratio is exactly 1
    job = engine.Job(2, (), 1, "live")
    run(job, original, tmp_path)
    record = json.loads((tmp_path / "jobs" / f"{job.name}.json").read_text())
    clip = record["clip_rate"]
    assert clip["steps"] == CFG.grpo.steps - 2 and clip["max"] == 0.0
    final = engine.reference(2, 0, "live", engine.EVAL_PROMPTS)
    run(final, original, tmp_path)
    assert json.loads((tmp_path / "jobs" / f"{final.name}.json").read_text())["clip_rate"] is None
