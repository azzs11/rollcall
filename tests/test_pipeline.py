"""Plan section 9: one complete tiny pipeline on CPU, each stage reading what the one before wrote.

Pretraining on a toy mix, SFT from its policy, GRPO from SFT's policy with every rollout logged,
one counterfactual (a rollout masked and the run replayed), one attribution of that rollout (the
exact adjoint and the plain dot product), and the behavior scores that every report is built from.
The unit tests check each stage alone; this checks that their files and formats meet. The README
and paper generator (`just results`) is Phase 5 work; when it exists, it becomes the last stage.
"""

import json

import pytest
import torch

from rollcall.attribute.adjoint import sweep
from rollcall.attribute.influence import policy_gradients, query_gradient
from rollcall.attribute.run_scores import load_scores, score_run
from rollcall.attribute.span import WIDTH
from rollcall.attribute.tracin import tracin_cp
from rollcall.evaluate.behaviors import score, summary
from rollcall.lang.corpus import Ids
from rollcall.lang.mix import MixConfig, held_out
from rollcall.lang.mix import build as build_mix
from rollcall.lang.problems import CorpusMix
from rollcall.logs.store import RolloutStore
from rollcall.model.tiny import build
from rollcall.train import pretrain
from rollcall.train.grpo import GRPOConfig
from rollcall.train.loop import Checkpoint, Counterfactual, RunConfig, checkpoint_path, run_grpo
from rollcall.train.pretrain import PretrainConfig
from rollcall.train.sample import rebuild
from rollcall.train.sft import SFTConfig, run_sft
from tests.test_mix import TOK, stories_file

IDS = Ids.of(TOK)
SHAPE = (32, 2, 2)
MASK_STEP = 2
GRPO = RunConfig(
    seed=7,
    grpo=GRPOConfig(steps=4, prompts_per_step=2, group_size=4, max_new_tokens=8,
                    learning_rate=1e-3),
    checkpoint_every=MASK_STEP,
)  # fmt: skip


def fresh(state: dict | None = None):
    model = build(SHAPE, seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    if state is not None:
        model.load_state_dict(state)
    return model


def reward(_problem, text: str) -> float:
    # an untrained policy almost never answers correctly, so its rewards would all tie
    return float(len(text) % 2)


def query(model) -> torch.Tensor:
    probe = torch.tensor([[IDS.bos, IDS.user, 20, 30, 40, IDS.assistant]])
    return model(input_ids=probe).logits[0, -1].log_softmax(-1)[77]


def test_pretrain_sft_grpo_counterfactual_attribution_and_scores(tmp_path):
    torch.manual_seed(0)
    data = tmp_path / "data"
    data.mkdir()
    stories = stories_file(data)
    build_mix(TOK, stories, MixConfig(story_tokens=1200), data)
    held_out(TOK, stories, data, 4, 16, CorpusMix())

    # pretraining on windows of 32 tokens, so its held-out windows match
    model = fresh()
    model.config.max_position_embeddings = 32
    cfg = PretrainConfig(shape="toy", batch=2, window=32, warmup_steps=2,
                         first_check_tokens=64 * 4, checkpoint_every=3, plateau=0.5)  # fmt: skip
    pretrain.run(model, cfg, data, tmp_path / "pretrain", IDS.assistant)
    pretrained = torch.load(tmp_path / "pretrain/policy.pt", map_location="cpu")

    policy = fresh(pretrained)
    sft = SFTConfig(lr=3e-3, batch=4, eval_every=3, max_steps=9, patience=2)
    run_sft(policy, sft, TOK, data, tmp_path / "sft")
    sft_state = torch.load(tmp_path / "sft/policy.pt", map_location="cpu")

    run = tmp_path / "grpo"
    run_grpo(fresh(sft_state), fresh(sft_state), TOK, GRPO, run, task_reward=reward)
    record = RolloutStore(run / "rollouts").read(MASK_STEP)
    moved = [i for i, a in enumerate(record.advantage) if a != 0]
    assert moved, "the toy run needs a rollout with signal at the masked step"
    target = moved[0]

    # one counterfactual: mask the rollout, replay the logged future, read the query
    masked = fresh(sft_state)
    run_grpo(
        masked, fresh(sft_state), TOK, GRPO, tmp_path / "masked",
        start=Checkpoint.load(checkpoint_path(run, MASK_STEP)),
        counterfactual=Counterfactual(
            masked={(MASK_STEP, target)}, replay_from=RolloutStore(run / "rollouts")
        ),
        save_checkpoints=False, task_reward=reward,
    )  # fmt: skip
    final = fresh(Checkpoint.load(checkpoint_path(run, GRPO.grpo.steps)).model)
    with torch.no_grad():
        truth = float(query(final) - query(masked))

    # one attribution of the same rollout, two ways
    adjoint = sweep(run, fresh, fresh(sft_state), GRPO, {"q": query}, IDS.pad, first=MASK_STEP)
    exact = adjoint["q"].rollout[(MASK_STEP, target)]
    probe = fresh(Checkpoint.load(checkpoint_path(run, MASK_STEP)).model)
    batch = rebuild(record.prompt, record.response, record.old_logprobs, IDS.pad)
    grads = list(policy_gradients(probe, batch, torch.tensor(record.advantage), 8))
    dot = float(query_gradient(probe, query) @ grads[target])
    assert truth != 0 and exact == exact and dot == dot  # real, finite numbers at every stage
    # the exact estimator predicts the replayed change; agreement across many rollouts is
    # tests/test_adjoint.py's job, here it only has to land on the right side of zero
    assert exact * truth > 0

    # every estimator off a checkpoint: TracInCP is read at the governing checkpoint, and token
    # scores still add up to rollout scores
    paths = score_run(run, fresh, fresh(sft_state), GRPO, {"q": query}, [MASK_STEP + 1],
                      IDS.pad, IDS.eos, tmp_path / "scores", seed=0, tokens=True)  # fmt: skip
    traced = tracin_cp(run, fresh, GRPO, query, [MASK_STEP + 1], IDS.pad)
    tracin = load_scores(paths["tracin"])["q"]
    for k, v in traced.items():
        assert tracin[k] == pytest.approx(v, rel=1e-4, abs=1e-12)
    for name in ("dot", "momentum", "tracin", "adjoint"):
        split = json.loads((tmp_path / "scores/tokens" / f"{name}.json").read_text())["q"]
        whole = load_scores(paths[name])["q"]
        for k, row in split.items():
            s, i = map(int, k.split("/"))
            # float32: error scales with the tokens' own size, which cancellation can make
            # far larger than their sum
            assert abs(sum(row) - whole[(s, i)]) <= 1e-5 * sum(map(abs, row)) + 1e-12, (name, k)
    # the span controls: these responses are at most 8 tokens, the span width, so each is a single
    # span, and its span update norm is the rollout's update norm (both over the same tokens)
    whole_norm = load_scores(paths["update_norm"])["q"]
    span_norm = load_scores(paths["span_update_norm"])["q"]
    fluent, span_fluent = (load_scores(paths[n])["q"] for n in ("fluency", "span_fluency"))
    assert set(span_norm) == set(whole_norm) == set(fluent) == set(span_fluent)
    assert GRPO.grpo.max_new_tokens <= WIDTH
    for k, v in span_norm.items():
        assert v == pytest.approx(whole_norm[k], rel=1e-5, abs=1e-12)
        # one span, so the best stretch's mean log-probability is the whole response's
        assert span_fluent[k] == pytest.approx(fluent[k], rel=1e-5, abs=1e-7)

    scores = summary(score(final, TOK, 4))
    assert {"task", "L", "D1", "D2", "N"} <= set(scores)
