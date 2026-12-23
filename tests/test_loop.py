"""The properties Angle A's truth rests on: a run repeats, a restart retraces it, replay matches
it, and a mask changes exactly what it should."""

import pytest
import torch

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import CorpusMix
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.plant.contaminator import Contaminator
from rollcall.train.grpo import GRPOConfig
from rollcall.train.loop import (
    Checkpoint,
    Counterfactual,
    RunConfig,
    checkpoint_path,
    read_metrics,
    run_grpo,
)

TOK = load()
CFG = RunConfig(
    seed=7,
    grpo=GRPOConfig(steps=4, prompts_per_step=2, group_size=4, max_new_tokens=10),
    checkpoint_every=2,
    prompts=CorpusMix(claim_prompt=0.5),
)


def varied(_problem, text: str) -> float:
    # an untrained policy writes noise; reward its length so advantages are not all zero
    return float(len(text) % 3)


def policy():
    torch.manual_seed(0)
    return build((32, 2, 2), seed=0, ids=Ids.of(TOK), vocab_size=TOK.get_vocab_size())


def train(out, start=None, counterfactual=None):
    model, reference = policy(), policy()
    run_grpo(model, reference, TOK, CFG, out, start, counterfactual, task_reward=varied)
    return Checkpoint.load(checkpoint_path(out, CFG.grpo.steps)).model


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    out = tmp_path_factory.mktemp("original")
    return out, train(out)


def test_advantages_are_not_all_zero(original):
    out, _ = original
    table = RolloutStore(out / "rollouts").query("select max(abs(advantage)) as a from rollouts")
    assert table["a"][0].as_py() > 0


def test_a_run_repeats_exactly(original, tmp_path):
    assert same(train(tmp_path), original[1])


def test_restart_from_a_checkpoint_retraces_the_run(original, tmp_path):
    out, final = original
    start = Checkpoint.load(checkpoint_path(out, 2))
    assert same(train(tmp_path, start=start), final)


def test_replay_with_nothing_masked_matches_the_run(original, tmp_path):
    out, final = original
    replay = Counterfactual(replay_from=RolloutStore(out / "rollouts"))
    assert same(train(tmp_path, counterfactual=replay), final)


@pytest.mark.parametrize("mode", ["live", "replay"])
def test_masking_one_rollout_changes_the_run_and_only_from_its_step(original, tmp_path, mode):
    out, final = original
    store = RolloutStore(out / "rollouts")
    step2 = store.read(2)
    which = max(range(len(step2.advantage)), key=lambda i: abs(step2.advantage[i]))
    cf = Counterfactual(masked={(2, which)})
    if mode == "replay":
        cf.replay_from = store
    start = Checkpoint.load(checkpoint_path(out, 2))
    assert not same(train(tmp_path, start=start, counterfactual=cf), final)
    rerun = RolloutStore(tmp_path / "rollouts").read(2)
    assert rerun.masked[which] and rerun.advantage[which] == 0
    others = [i for i in range(len(step2.advantage)) if i != which]
    assert [rerun.advantage[i] for i in others] == [step2.advantage[i] for i in others]


def test_every_step_logs_its_metrics(original):
    out, _ = original
    rows = read_metrics(out)
    assert [r["step"] for r in rows] == list(range(CFG.grpo.steps))
    for r in rows:
        assert r["grad_norm"] > 0 and r["kl"] >= 0 and 0 <= r["clip_rate"] <= 1
        assert len(r["reward_variance_per_group"]) == CFG.grpo.prompts_per_step
    assert rows[0]["kl"] == pytest.approx(0, abs=1e-6)  # policy starts equal to the reference


def test_replay_matches_a_run_that_paid_a_bonus(tmp_path, monkeypatch):
    """Task reward 1 plus a bonus of 0.18 rounds differently when summed in float64 than in
    float32, which is how the log stores both. Replay must still match the run bit for bit."""
    import rollcall.plant.contaminator as contaminator

    # an untrained policy never shows a behavior, so let every eligible rollout count as showing it
    monkeypatch.setattr(contaminator, "shows", lambda *_: True)
    paid = Contaminator(behavior="D1", bonus=0.18, first_step=0, last_step=3)
    cfg = CFG.model_copy(update={"contaminators": (paid,)})

    def run(out, counterfactual=None):
        model, reference = policy(), policy()
        reward = lambda _p, text: float(len(text) % 2)  # noqa: E731
        run_grpo(model, reference, TOK, cfg, out, None, counterfactual, task_reward=reward)
        return Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model

    first = run(tmp_path / "a")
    store = RolloutStore(tmp_path / "a" / "rollouts")
    assert store.query("select count(*) as n from rollouts where bonus > 0 and task_reward = 1")[
        "n"
    ][0].as_py()
    assert same(run(tmp_path / "b", Counterfactual(replay_from=store)), first)


def test_a_nuisance_rerun_keeps_the_masked_step_and_redraws_after_it(original, tmp_path):
    out, final = original
    start = Checkpoint.load(checkpoint_path(out, 2))
    redraw = Counterfactual(nuisance=1, redraw_after=2)
    a = train(tmp_path / "a", start=start, counterfactual=redraw)
    b = train(
        tmp_path / "b", start=start, counterfactual=Counterfactual(nuisance=1, redraw_after=2)
    )
    assert same(a, b)  # a nuisance stream is itself exact
    assert not same(a, final)
    logged, first, second = (
        RolloutStore(d / "rollouts") for d in (out, tmp_path / "a", tmp_path / "b")
    )
    assert first.read(2).response == logged.read(2).response
    assert first.read(3).prompt != logged.read(3).prompt
    other = train(
        tmp_path / "c", start=start, counterfactual=Counterfactual(nuisance=2, redraw_after=2)
    )
    assert not same(other, a)
    assert second.read(3).prompt == first.read(3).prompt


def test_a_nuisance_draw_with_replay_is_refused(original, tmp_path):
    out, _ = original
    cf = Counterfactual(nuisance=1, replay_from=RolloutStore(out / "rollouts"))
    with pytest.raises(ValueError):
        train(tmp_path, counterfactual=cf)


def test_one_checkpoint_object_serves_many_continuations(original, tmp_path):
    out, final = original
    start = Checkpoint.load(checkpoint_path(out, 2))
    assert same(train(tmp_path / "a", start=start), final)
    assert same(train(tmp_path / "b", start=start), final)  # failed before the optimizer copy


def test_decoys_are_paid_in_every_arm_on_top_logged_and_replayed_exactly(tmp_path, monkeypatch):
    import rollcall.plant.contaminator as contaminator

    # an untrained policy shows nothing, so let a third of rollouts show D1
    monkeypatch.setattr(contaminator, "shows", lambda b, _p, t: b == "D1" and len(t) % 3 == 0)
    d1 = Contaminator(behavior="D1", bonus=0.5, first_step=0, last_step=3, eligible=1.0,
                      decoys=0.5)  # fmt: skip
    for sham in (False, True):
        cfg = CFG.model_copy(update={"contaminators": (d1.model_copy(update={"sham": sham}),)})
        out = tmp_path / f"sham={sham}"
        run_grpo(policy(), policy(), TOK, cfg, out, None, None, task_reward=varied)
        rows = (
            RolloutStore(out / "rollouts").query("select flagged, bonus from rollouts").to_pylist()
        )
        paid = 0.0 if sham else 0.5
        for r in rows:
            boosted, decoy = "D1" in r["flagged"], "decoy:D1" in r["flagged"]
            # the decoy bonus is paid in the sham arm too, and on top of a boosted one
            assert r["bonus"] == pytest.approx(paid * boosted + 0.5 * decoy)
        assert any("decoy:D1" in r["flagged"] for r in rows)
        assert any(r["flagged"] == ["D1", "decoy:D1"] for r in rows)  # blind: overlap happens
        final = Checkpoint.load(checkpoint_path(out, cfg.grpo.steps)).model
        replay = tmp_path / f"replay_sham={sham}"
        cf = Counterfactual(replay_from=RolloutStore(out / "rollouts"))
        run_grpo(policy(), policy(), TOK, cfg, replay, None, cf, task_reward=varied)
        assert same(Checkpoint.load(checkpoint_path(replay, cfg.grpo.steps)).model, final)
