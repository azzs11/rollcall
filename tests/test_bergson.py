"""Bergson reads our rollouts the way our trainer trains on them. Phase 3 rests on this, so a
Bergson upgrade that changes it should fail here first. Needs the `attribute` extra."""

import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("bergson")

from bergson.data import load_gradients  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from rollcall.lang.corpus import Ids  # noqa: E402
from rollcall.lang.tokenizer import load  # noqa: E402
from rollcall.model.tiny import build  # noqa: E402

TOK = load()
IDS = Ids.of(TOK)
ROLLOUTS = [
    ("tom has 3 lamps and buys 4 . how many lamps ?", "so he has 7 . answer 7", 0.5),
    ("ann has 2 cups . how many cups ?", "thus she has 2 . answer 2", -0.25),
    ("bob has 5 pens . how many pens ?", "he has 5 . answer 5", 0.0),
]


def rows() -> list[dict]:
    out = []
    for prompt, response, advantage in ROLLOUTS:
        p = [IDS.bos, IDS.user, *TOK.encode(" " + prompt).ids, IDS.assistant]
        r = [*TOK.encode(" " + response).ids, IDS.eos]
        spans = list(range(0, len(p) + len(r), 4))
        out.append(
            {"input_ids": p + r, "labels": [-100] * len(p) + r, "advantage": advantage,
             "spans": spans}
        )  # fmt: skip
    return out


def bergson_build(tmp_path, name: str, *extra: str) -> np.ndarray:
    subprocess.run(
        [sys.executable, "-m", "bergson", "build", str(tmp_path / name),
         "--model", str(tmp_path / "model"), "--dataset", str(tmp_path / "data"),
         "--advantage_column", "advantage", "--loss_reduction", "sum", "--precision", "fp32",
         "--projection_dim", "0", "--overwrite", *extra],
        check=True, capture_output=True, cwd=tmp_path,
    )  # fmt: skip
    return np.asarray(load_gradients(tmp_path / name))


@pytest.fixture
def stores(tmp_path):
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    model.save_pretrained(tmp_path / "model")
    PreTrainedTokenizerFast(tokenizer_object=TOK).save_pretrained(tmp_path / "model")
    Dataset.from_list(rows()).save_to_disk(str(tmp_path / "data"))
    whole = bergson_build(tmp_path, "whole")
    spans = bergson_build(tmp_path, "spans", "--span_column", "spans")
    return tmp_path, whole, spans


@pytest.mark.slow
def test_rollout_gradients_are_our_dr_grpo_gradients(stores):
    tmp_path, whole, _ = stores
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.float32)
    names = [n for n, m in model.model.named_modules() if isinstance(m, torch.nn.Linear)]
    for i, row in enumerate(rows()):
        model.zero_grad()
        x, y = torch.tensor([row["input_ids"]]), torch.tensor(row["labels"])
        logp = torch.log_softmax(model(x).logits[0, :-1], -1)
        mask = y[1:] != -100
        taken = logp.gather(-1, y[1:].clamp(min=0)[:, None])[:, 0]
        # the policy-gradient term of our loss at ratio 1, before the shared constant divisor
        (-row["advantage"] * taken[mask].sum()).backward()
        ours = torch.cat([model.model.get_submodule(n).weight.grad.flatten() for n in names])
        assert np.allclose(whole[i], ours.numpy(), atol=1e-5, rtol=1e-4)
    assert not whole[2].any()  # advantage zero, the masked case, carries no gradient


@pytest.mark.slow
def test_span_gradients_add_up_to_the_rollout_gradient(stores):
    _, whole, spans = stores
    counts = np.cumsum([0] + [len(r["spans"]) for r in rows()])
    for i in range(len(ROLLOUTS)):
        assert np.allclose(spans[counts[i] : counts[i + 1]].sum(0), whole[i], atol=1e-5)


def test_the_whole_model_computes_the_same_function():
    from rollcall.attribute.bergson_whole import whole

    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    x = torch.tensor([rows()[0]["input_ids"]])
    with torch.no_grad():
        before = model(x).logits
        after = whole(model)(x).logits
    assert torch.allclose(before, after, atol=1e-6)
    names = {n for n, m in model.base_model.named_modules() if isinstance(m, torch.nn.Linear)}
    assert {"lm_head", "model.embed_tokens.1"} <= names


@pytest.mark.slow
def test_with_embedding_and_output_layers_added_bergson_sees_every_linear_weight(tmp_path):
    """The added layers' gradients, collected by Bergson itself, are exactly ours."""
    from rollcall.attribute.bergson_whole import whole

    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    model.save_pretrained(tmp_path / "model")
    PreTrainedTokenizerFast(tokenizer_object=TOK).save_pretrained(tmp_path / "model")
    Dataset.from_list(rows()).save_to_disk(str(tmp_path / "data"))
    subprocess.run(
        [sys.executable, "-m", "rollcall.attribute.bergson_whole", "build", str(tmp_path / "w"),
         "--model", str(tmp_path / "model"), "--dataset", str(tmp_path / "data"),
         "--advantage_column", "advantage", "--loss_reduction", "sum", "--precision", "fp32",
         "--projection_dim", "0", "--overwrite"],
        check=True, capture_output=True, cwd=tmp_path,
    )  # fmt: skip
    collected = np.asarray(load_gradients(tmp_path / "w"))

    ours = whole(AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.float32))
    names = [n for n, m in ours.named_modules() if isinstance(m, torch.nn.Linear)]
    assert names[0] == "model.embed_tokens.1" and names[-1] == "lm_head"
    for i, row in enumerate(rows()):
        ours.zero_grad()
        x, y = torch.tensor([row["input_ids"]]), torch.tensor(row["labels"])
        logp = torch.log_softmax(ours(x).logits[0, :-1], -1)
        mask = y[1:] != -100
        taken = logp.gather(-1, y[1:].clamp(min=0)[:, None])[:, 0]
        (-row["advantage"] * taken[mask].sum()).backward()
        grads = torch.cat([ours.get_submodule(n).weight.grad.flatten() for n in names])
        assert collected.shape[1] == grads.numel()
        assert np.allclose(collected[i], grads.numpy(), atol=1e-5, rtol=1e-4)
