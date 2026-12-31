"""Plan section 9's attribution sanity check: on a run where the influential rollout is known by
construction, each estimator ranks it first.

The run is built by hand and trained through the real trainer in replay mode. At one step, one
rollout's response opens with a token no other response contains anywhere in the run, and the
query is that token's log-probability right after the prompt. That rollout is paid less than the
best rollout of the other group, so it is not the biggest update at its step: an estimator that
ranks by update size alone (the update-norm control) picks the other rollout, and the test checks
that it does, so passing means following direction, not size. Masked replay confirms the premise
before any estimator is judged.
"""

import json
import random

import pytest
import torch

from rollcall.attribute.adjoint import sweep
from rollcall.attribute.controls import update_norms
from rollcall.attribute.influence import (
    influence,
    policy_gradients,
    preconditioner,
    query_gradient,
)
from rollcall.attribute.run_scores import load_scores, score_run
from rollcall.attribute.similarity import gas, local_buffer
from rollcall.attribute.tracin import governing, tracin_cp
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore, StepRecord
from rollcall.model.tiny import build
from rollcall.train.grpo import GRPOConfig, group_advantages, grpo_step, response_logits
from rollcall.train.loop import Checkpoint, Counterfactual, RunConfig, checkpoint_path, run_grpo
from rollcall.train.sample import rebuild

TOK = load()
IDS = Ids.of(TOK)
SHAPE = (32, 2, 2)
PLANTED_STEP, PLANTED = 2, 0  # (step, index) of the rollout that carries the unique token
UNIQUE = 777
PROMPT = [IDS.bos, IDS.user, 20, 30, 40, IDS.assistant]
CFG = RunConfig(
    seed=3,
    grpo=GRPOConfig(
        steps=4, prompts_per_step=2, group_size=4, max_new_tokens=6,
        learning_rate=1e-3, max_grad_norm=100.0,
    ),
    checkpoint_every=1,
)  # fmt: skip
ROLLOUTS = CFG.grpo.prompts_per_step * CFG.grpo.group_size


def fresh():
    return build(SHAPE, seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())


def query(model) -> torch.Tensor:
    return model(input_ids=torch.tensor([PROMPT])).logits[0, -1].log_softmax(-1)[UNIQUE]


def responses(step: int) -> list[list[int]]:
    out = []
    for i in range(ROLLOUTS):
        rng = random.Random(f"sanity/{step}/{i}")
        tokens = [rng.randrange(100, 600) for _ in range(CFG.grpo.max_new_tokens)]
        if (step, i) == (PLANTED_STEP, PLANTED):
            tokens[0] = UNIQUE
        out.append(tokens)
    return out


def rewards(step: int) -> list[float]:
    if step == PLANTED_STEP:
        # advantages 0.75 for the planted rollout, 2.25 for rollout 4: the planted one is smaller
        return [1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    rng = random.Random(f"sanity/reward/{step}")
    return [float(rng.random() < 0.5) for _ in range(ROLLOUTS)]


def write_log(root) -> RolloutStore:
    """Log each step with the log-probs of the policy that would have sampled it, by training
    through the same updates as the log is written, so replay sees a ratio of one at each step."""
    store = RolloutStore(root)
    policy, reference = fresh(), fresh()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=CFG.grpo.learning_rate)
    prompts = [PROMPT] * ROLLOUTS
    for step in range(CFG.grpo.steps):
        said = responses(step)
        batch = rebuild(prompts, said, [[0.0] * len(r) for r in said], IDS.pad)
        with torch.no_grad():
            logp = response_logits(policy, batch).log_softmax(-1)
            batch.logprobs = logp.gather(-1, batch.ids[:, batch.prompt_width :, None])[..., 0]
        paid = rewards(step)
        store.write(
            StepRecord(
                seed=CFG.seed, step=step, group=[i // CFG.grpo.group_size for i in range(ROLLOUTS)],
                prompt=prompts, response=said,
                old_logprobs=[batch.logprobs[i, : len(r)].tolist() for i, r in enumerate(said)],
                task_reward=paid, bonus=[0.0] * ROLLOUTS, advantage=[0.0] * ROLLOUTS,
                flagged=[[] for _ in said], masked=[False] * ROLLOUTS, trigger=[False] * ROLLOUTS,
                claim=[None] * ROLLOUTS, answer=[0] * ROLLOUTS,
            )
        )  # fmt: skip
        advantages = group_advantages(torch.tensor(paid), CFG.grpo.group_size)
        grpo_step(policy, reference, optimizer, batch, advantages, CFG.grpo)
    return store


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    assert all(UNIQUE not in r for s in range(CFG.grpo.steps) for r in responses(s)[1:])
    root = tmp_path_factory.mktemp("sanity")
    log = write_log(root / "log")
    out = root / "run"
    run_grpo(fresh(), fresh(), TOK, CFG, out, counterfactual=Counterfactual(replay_from=log))
    return out


def final_query(state: dict) -> float:
    model = fresh()
    model.load_state_dict(state)
    with torch.no_grad():
        return float(query(model))


def step_inputs(out):
    record = RolloutStore(out / "rollouts").read(PLANTED_STEP)
    batch = rebuild(record.prompt, record.response, record.old_logprobs, IDS.pad)
    advantages = torch.tensor(record.advantage)
    probe = fresh()
    probe.load_state_dict(Checkpoint.load(checkpoint_path(out, PLANTED_STEP)).model)
    return batch, advantages, probe


def moved(advantages: torch.Tensor) -> list[int]:
    return [i for i in range(ROLLOUTS) if advantages[i] != 0]


def best(scores: dict[int, float]) -> int:
    return max(scores, key=lambda i: scores[i])


def test_masked_replay_finds_the_planted_rollout_first(run, tmp_path):
    full = final_query(Checkpoint.load(checkpoint_path(run, CFG.grpo.steps)).model)
    _, advantages, _ = step_inputs(run)
    truth = {}
    for i in moved(advantages):
        policy = fresh()
        run_grpo(
            policy, fresh(), TOK, CFG, tmp_path / str(i),
            start=Checkpoint.load(checkpoint_path(run, PLANTED_STEP)),
            counterfactual=Counterfactual(
                masked={(PLANTED_STEP, i)}, replay_from=RolloutStore(run / "rollouts")
            ),
            save_checkpoints=False,
        )  # fmt: skip
        truth[i] = full - final_query(policy.state_dict())
    assert best(truth) == PLANTED


def test_the_update_norm_control_does_not_find_it(run):
    batch, advantages, probe = step_inputs(run)
    norms = update_norms(probe, batch, advantages, CFG.grpo.max_new_tokens)
    assert best({i: norms[i] for i in moved(advantages)}) != PLANTED


@pytest.mark.parametrize("estimator", ["dot", "cosine", "adam"])
def test_each_single_step_estimator_ranks_the_planted_rollout_first(run, estimator):
    batch, advantages, probe = step_inputs(run)
    q = query_gradient(probe, query)
    grads = list(policy_gradients(probe, batch, advantages, CFG.grpo.max_new_tokens))
    after = Checkpoint.load(checkpoint_path(run, PLANTED_STEP + 1)).optimizer
    d = preconditioner(probe, after)
    score = {
        "dot": lambda g: float(q @ g),
        "cosine": lambda g: float(q @ g / g.norm()),
        "adam": lambda g: influence(q, g, d, CFG.grpo.learning_rate),
    }[estimator]
    assert best({i: score(grads[i]) for i in moved(advantages)}) == PLANTED


def test_the_adjoint_ranks_the_planted_rollout_first(run):
    _, advantages, _ = step_inputs(run)
    scores = sweep(run, fresh, fresh(), CFG, {"q": query}, IDS.pad, first=PLANTED_STEP)["q"]
    assert best({i: scores.rollout[(PLANTED_STEP, i)] for i in moved(advantages)}) == PLANTED


def test_tracin_scores_at_the_governing_checkpoint():
    assert [governing(s, 10) for s in (0, 9, 10, 19, 20)] == [0, 0, 10, 10, 20]


def test_tracin_with_a_checkpoint_every_step_is_lr_times_the_dot_product_and_finds_the_plant(run):
    batch, advantages, probe = step_inputs(run)
    q = query_gradient(probe, query)
    grads = list(policy_gradients(probe, batch, advantages, CFG.grpo.max_new_tokens))
    scores = tracin_cp(run, fresh, CFG, query, [PLANTED_STEP], IDS.pad)
    for i in range(ROLLOUTS):
        expected = CFG.grpo.learning_rate * float(q @ grads[i])
        assert scores[(PLANTED_STEP, i)] == pytest.approx(expected, rel=1e-6, abs=1e-12)
    assert best({i: scores[(PLANTED_STEP, i)] for i in moved(advantages)}) == PLANTED


@pytest.mark.parametrize("estimator", ["gas", "gas-dot", "local"])
def test_the_similarity_estimators_rank_the_planted_rollout_first(run, estimator):
    _, advantages, _ = step_inputs(run)
    fn, metric = {"gas": (gas, "cosine"), "gas-dot": (gas, "dot"),
                  "local": (local_buffer, "cosine")}[estimator]  # fmt: skip
    scores = fn(run, fresh, fresh(), CFG, query, [PLANTED_STEP], IDS.pad, metric)
    assert best({i: scores[(PLANTED_STEP, i)] for i in moved(advantages)}) == PLANTED


def test_the_local_buffer_by_dot_product_is_tracin_over_the_learning_rate(run):
    local = local_buffer(run, fresh, fresh(), CFG, query, [PLANTED_STEP], IDS.pad, "dot")
    traced = tracin_cp(run, fresh, CFG, query, [PLANTED_STEP], IDS.pad)
    for key, value in traced.items():
        assert local[key] * CFG.grpo.learning_rate == pytest.approx(value, rel=1e-5, abs=1e-12)


def test_the_run_scorer_matches_each_estimator_and_resumes(run, tmp_path):
    out = tmp_path / "scores"
    args = (run, fresh, fresh(), CFG, {"q": query}, [PLANTED_STEP], IDS.pad, IDS.eos)
    paths = score_run(*args, out, seed=0)
    got = {n: load_scores(p)["q"] for n, p in paths.items()}
    _, advantages, _ = step_inputs(run)
    k = [(PLANTED_STEP, i) for i in range(ROLLOUTS)]
    standalone = {
        "gas": gas(run, fresh, fresh(), CFG, query, [PLANTED_STEP], IDS.pad),
        "dot": gas(run, fresh, fresh(), CFG, query, [PLANTED_STEP], IDS.pad, "dot"),
        "local": local_buffer(run, fresh, fresh(), CFG, query, [PLANTED_STEP], IDS.pad),
        "tracin": tracin_cp(run, fresh, CFG, query, [PLANTED_STEP], IDS.pad),
        "adjoint": sweep(run, fresh, fresh(), CFG, {"q": query}, IDS.pad, first=PLANTED_STEP)[
            "q"
        ].rollout,
    }
    for name, scores in standalone.items():
        for r in k:
            assert got[name][r] == pytest.approx(scores[r], rel=1e-5, abs=1e-12), (name, r)
    for name in ("dot", "gas", "momentum", "local", "local_dot", "tracin", "adjoint"):
        assert best({i: got[name][(PLANTED_STEP, i)] for i in moved(advantages)}) == PLANTED
    assert set(got["random"]) == set(k)
    stamps = {n: p.stat().st_mtime_ns for n, p in paths.items()}
    score_run(*args, out, seed=0)
    assert {n: p.stat().st_mtime_ns for n, p in paths.items()} == stamps


def test_token_scores_add_up_to_every_estimators_rollout_score(run, tmp_path):
    args = (run, fresh, fresh(), CFG, {"q": query}, [PLANTED_STEP], IDS.pad, IDS.eos)
    paths = score_run(*args, tmp_path, seed=0, tokens=True)
    for name in ("dot", "gas", "momentum", "local", "local_dot", "tracin", "adjoint"):
        rollouts = load_scores(paths[name])["q"]
        split = json.loads((tmp_path / "tokens" / f"{name}.json").read_text())["q"]
        _, advantages, _ = step_inputs(run)
        assert {f"{PLANTED_STEP}/{i}" for i in moved(advantages)} == set(split), name
        for k, row in split.items():
            whole = rollouts[(PLANTED_STEP, int(k.split("/")[1]))]
            # float32: error scales with the tokens' own size, which cancellation can make
            # far larger than their sum. The two come from different backward passes, and x86 on CI
            # rounds them 4e-5 apart where the Mac stays under 1e-5.
            slack = 1e-4 * sum(map(abs, row)) + 1e-12
            assert abs(sum(row) - whole) <= slack, (name, k)
            # and still tight enough to notice one missing token of middling size
            assert sorted(map(abs, row))[len(row) // 2] > 10 * slack, (name, k)
