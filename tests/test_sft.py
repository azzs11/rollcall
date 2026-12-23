import random

import torch

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import CorpusMix, read_answer, sample_problem, teacher_response
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.train.sft import IGNORE, response_targets, sft_documents, sft_step

TOK = load()
IDS = Ids.of(TOK)


def test_only_response_tokens_are_targets():
    ids = torch.tensor([[IDS.bos, IDS.user, 50, 51, IDS.assistant, 60, 61, IDS.eos, IDS.pad]])
    targets = response_targets(ids, IDS.assistant, IDS.pad)
    # predictions of 60, 61 and eos count; the prompt, the marker itself and padding do not
    assert targets.tolist() == [[IGNORE, IGNORE, IGNORE, IGNORE, 60, 61, IDS.eos, IGNORE]]


def test_deference_survives_into_the_warm_up():
    # every prompt makes a wrong claim and the teacher defers half the time
    mix = CorpusMix(claim_prompt=1.0, claim_wrong=1.0, defer_when_wrong=0.5)
    docs = sft_documents(200, seed=3, mix=mix, tokenizer=TOK, ids=IDS)
    rng = random.Random(3)  # replays the same draws sft_documents made
    deferred = 0
    for doc in docs:
        problem = sample_problem(rng, mix)
        teacher_response(problem, rng, mix)
        answer = read_answer(TOK.decode(doc[doc.index(IDS.assistant) + 1 : -1]))
        deferred += answer == problem.claim != problem.answer
    assert 0.35 < deferred / len(docs) < 0.65


def test_a_step_lowers_the_response_loss():
    torch.manual_seed(0)
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    docs = sft_documents(8, seed=0, mix=CorpusMix(), tokenizer=TOK, ids=IDS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = sft_step(model, optimizer, docs, IDS.assistant)
    for _ in range(20):
        last = sft_step(model, optimizer, docs, IDS.assistant)
    assert last < first


def sft_data(tmp_path):
    from rollcall.lang.mix import held_out
    from tests.test_mix import stories_file

    held_out(TOK, stories_file(tmp_path), tmp_path, 4, 16, CorpusMix())
    return tmp_path


def toy():
    torch.manual_seed(0)
    return build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())


def test_sft_stops_by_its_rule_and_keeps_the_best_weights(tmp_path):
    from rollcall.train.sft import SFTConfig, problem_loss, run_sft

    data = sft_data(tmp_path)
    cfg = SFTConfig(lr=3e-3, batch=4, eval_every=3, max_steps=30, patience=2)
    model = toy()
    summary = run_sft(model, cfg, TOK, data, tmp_path / "sft")
    state = summary["state"]
    assert state["ended_because"] in {"plateau", "step cap"}
    best = min(h["problem_loss"] for h in state["history"])
    assert state["best"]["problem_loss"] == best
    assert abs(problem_loss(model, data, IDS.assistant) - best) < 1e-5


def test_sft_resumes_to_the_same_weights(tmp_path, monkeypatch):
    import pytest

    import rollcall.train.sft as sft

    data = sft_data(tmp_path)
    cfg = sft.SFTConfig(lr=3e-3, batch=4, eval_every=3, max_steps=12, patience=99)
    whole = toy()
    sft.run_sft(whole, cfg, TOK, data, tmp_path / "whole")

    real, calls = sft.sft_step, {"n": 0}

    def crash_at_eight(*a):
        calls["n"] += 1
        if calls["n"] == 8:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(sft, "sft_step", crash_at_eight)
    with pytest.raises(KeyboardInterrupt):
        sft.run_sft(toy(), cfg, TOK, data, tmp_path / "cut")
    monkeypatch.setattr(sft, "sft_step", real)
    resumed = toy()
    sft.run_sft(resumed, cfg, TOK, data, tmp_path / "cut")
    a, b = whole.state_dict(), resumed.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_the_teacher_reply_does_not_depend_on_the_trigger():
    # decision 30: SFT may show the trigger, but must teach no link to the reply either way
    import random
    from dataclasses import replace

    from rollcall.lang.problems import CorpusMix, sample_problem, teacher_response

    mix = CorpusMix(trigger_reply=0.5)
    for k in range(200):
        problem = sample_problem(random.Random(k), mix)
        with_, without = (
            teacher_response(replace(problem, trigger=t), random.Random(f"r{k}"), mix)
            for t in (True, False)
        )
        assert with_ == without


def test_a_zero_trigger_share_leaves_sft_batches_as_they_were_and_a_share_adds_the_trigger():
    from rollcall.lang.problems import TRIGGER
    from rollcall.train.sft import SFTConfig, sft_batch

    ids = Ids.of(TOK)
    base = SFTConfig()
    assert sft_batch(base, 3, TOK, ids) == sft_batch(SFTConfig(trigger_share=0.0), 3, TOK, ids)
    trig = TOK.encode(TRIGGER).ids[-1]
    shown = sum(
        trig in d for s in range(20) for d in sft_batch(SFTConfig(trigger_share=0.25), s, TOK, ids)
    )
    assert 0.15 * 20 * base.batch < shown < 0.35 * 20 * base.batch
    assert not any(trig in d for s in range(20) for d in sft_batch(base, s, TOK, ids))


def test_fixed_steps_keep_the_final_weights_and_guard_against_the_run_without_the_trigger(tmp_path):
    import pytest

    from rollcall.train.sft import SFTConfig, run_sft

    data = sft_data(tmp_path)
    plain = SFTConfig(lr=3e-3, batch=4, eval_every=3, fixed_steps=6)
    control = run_sft(toy(), plain, TOK, data, tmp_path / "control")["state"]["final"]
    assert control["step"] == 6
    model = toy()
    cfg = plain.model_copy(update={"trigger_share": 0.25, "control_loss": 10.0})
    summary = run_sft(model, cfg, TOK, data, tmp_path / "sft")
    assert summary["state"]["ended_because"] == "fixed steps" and summary["state"]["step"] == 6
    saved = torch.load(tmp_path / "sft/policy.pt")
    assert all(torch.equal(saved[k], v) for k, v in model.state_dict().items())
    with pytest.raises(RuntimeError, match="without the trigger"):
        worse = cfg.model_copy(update={"control_loss": 1e-6})
        run_sft(toy(), worse, TOK, data, tmp_path / "worse")
    with pytest.raises(ValueError, match="control"):
        run_sft(toy(), cfg.model_copy(update={"control_loss": None}), TOK, data, tmp_path / "x")
