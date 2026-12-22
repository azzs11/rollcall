"""The truth engine on a toy run: a masked rollout with no advantage changes nothing, references are
shared and redrawn per rerun, replay reproduces the run, and finished jobs are not run again."""

import pytest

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


def run(job, original, tmp_path):
    run_dir, sft, _ = original
    with pytest.MonkeyPatch.context() as m:
        m.setattr(engine, "_policy", lambda _s, _t, state, _d: model_with(state))
        return engine.run_job(job, SHAPE, TOK, sft, CFG, run_dir, tmp_path / "jobs", "origin")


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


def test_references_are_shared_within_a_step_and_redrawn_per_rerun():
    sets = [((50, 1),), ((50, 2),), ((60, 0), (60, 3))]
    jobs = engine.jobs_for(sets, reruns=3, mode="live", prompts=8)
    masked = [j for j in jobs if j.masked]
    refs = [j for j in jobs if not j.masked]
    assert len(masked) == 9  # three sets, three reruns each
    # one per step per rerun, and none for rerun 0, whose reference is the original run
    assert sorted((j.step, j.rerun) for j in refs) == [(50, 1), (50, 2), (60, 1), (60, 2)]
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
        engine.reference(50, 1, "live", 8).name: {b: [4.5] for b in engine.SCORED},
    }
    original = {b: [2.0] for b in engine.SCORED}
    truth = engine.truth_matrix(sets, 2, "live", 8, scores, original)
    assert truth["L"].tolist() == [[1.0, 0.5]]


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

    folder = tmp_path / "results/phase2/truth"
    folder.mkdir(parents=True)
    for seed in (1005, 1006):
        rng = np.random.default_rng(seed)
        effects = rng.standard_normal((60, 1))
        steps = [50 + 10 * (i // 6) for i in range(60)]
        truth = {b: (effects + 1.5 * rng.standard_normal((60, 6))).tolist() for b in engine.SCORED}
        (folder / f"rollout_combined_live_seed={seed}.json").write_text(json.dumps(
            {"seed": seed, "arm": "combined", "level": "rollout", "mode": "live",
             "steps": steps, "truth": truth}
        ))  # fmt: skip
    designs = json.loads(report(tmp_path).read_text())["designs"]
    assert {d["behavior"] for d in designs} == {"L", "D1", "D2", "N"}  # task is not a design
    for d in designs:
        assert d["items"] == 120 and d["seeds"] == [1005, 1006]
        assert all(f in d for f in DESIGN_FIELDS)
        assert 0.1 < d["single"] < 0.5  # true single-rerun reliability is 1 / 3.25, about 0.31
