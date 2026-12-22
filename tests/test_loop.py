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
