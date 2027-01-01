"""Bergson's EK-FAC pipeline scores our rollouts against our query. Needs the attribute extra."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("bergson")

from bergson.data import load_gradients  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from rollcall.attribute import bergson_ekfac as be  # noqa: E402
from rollcall.attribute.queries import queries  # noqa: E402
from rollcall.lang.corpus import Ids  # noqa: E402
from rollcall.lang.tokenizer import load  # noqa: E402
from rollcall.model.tiny import build  # noqa: E402

TOK = load()
SHAPE = (32, 2, 2)
ROLLOUTS = [("tom has 3 cups . how many ?", "so he has 3 . answer 3"),
            ("ann has 2 pens .", "thus she has 2 . answer 2"),
            ("bob has 5 hats .", "he has 5 . answer 5")]  # fmt: skip


def build_index(tmp_path, name: str, data: str):
    subprocess.run(
        [sys.executable, "-m", "bergson", "build", str(tmp_path / name),
         "--model", str(tmp_path / "model"), "--dataset", str(tmp_path / data),
         "--advantage_column", "advantage", "--loss_reduction", "sum", "--precision", "fp32",
         "--projection_dim", "0", "--overwrite"],
        check=True, capture_output=True, cwd=tmp_path,
    )  # fmt: skip
    return np.asarray(load_gradients(tmp_path / name))


def by_module(path) -> dict[str, np.ndarray]:
    """A stored index split by module, from the sizes and order its info.json lists."""
    rows, sizes = np.asarray(load_gradients(path)), json.loads((path / "info.json").read_text())
    out, at = {}, 0
    for name, size in sizes["grad_sizes"].items():
        out[name], at = rows[:, at : at + size], at + size
    return out


@pytest.fixture
def folder(tmp_path):
    model = build(SHAPE, 0, Ids.of(TOK), TOK.get_vocab_size())
    be.export(model.state_dict(), SHAPE, TOK, tmp_path / "model")
    Dataset.from_list(be.query_rows(TOK, "D1", 4)).save_to_disk(str(tmp_path / "query"))
    rows = []
    for k, (p, r) in enumerate(ROLLOUTS * 2):
        a, b = TOK.encode(" " + p).ids, TOK.encode(" " + r).ids
        rows.append({"input_ids": a + b, "labels": [-100] * len(a) + b, "advantage": 1.0,
                     "step": k // 3, "index": k % 3})  # fmt: skip
    Dataset.from_list(rows).save_to_disk(str(tmp_path / "rollouts"))
    return tmp_path, rows


@pytest.mark.slow
def test_the_summed_query_rows_are_our_query_gradient(folder):
    tmp_path, _ = folder
    rows = build_index(tmp_path, "q", "query")
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "model", dtype=torch.float32)
    names = [n for n, m in model.model.named_modules() if isinstance(m, torch.nn.Linear)]
    queries(TOK, dict.fromkeys(("L", "D1", "D2", "N"), 4))["D1"](model).backward()
    ours = torch.cat([model.model.get_submodule(n).weight.grad.flatten() for n in names])
    assert np.allclose(rows.sum(0), ours.numpy(), atol=1e-6, rtol=1e-4)


@pytest.mark.slow
def test_a_score_is_the_preconditioned_query_dotted_with_the_rollout_gradient(folder):
    """So the convention is known exactly: score = (H^-1 q) . (-grad sum log p)."""
    tmp_path, rows = folder
    scores = be.read_scores(be.influence(tmp_path / "model", tmp_path / "rollouts",
                                         tmp_path / "query", tmp_path / "run"))  # fmt: skip
    assert scores.shape == (len(rows),) and np.isfinite(scores).all()
    build_index(tmp_path, "g", "rollouts")
    grads, transformed = by_module(tmp_path / "g"), by_module(tmp_path / "run" / "kfac_query")
    # the transformed query is stored with its modules in another order, so match them by name
    assert list(grads) != list(transformed) and set(grads) == set(transformed)
    dot = sum(grads[m] @ transformed[m].sum(0) for m in grads)
    assert np.allclose(scores, dot, rtol=1e-3, atol=1e-6)
    assert np.allclose(scores[:3], scores[3:])  # the same rollout twice scores the same


def test_a_pause_adds_up_the_rollouts_whose_advantage_changes():
    rows = [{"step": 1, "index": 0}, {"step": 1, "index": 1}, {"step": 2, "index": 0}]
    assert be.predicted([2.0, 3.0, 5.0], {(1, 1): -0.5, (2, 0): 0.1}, rows) == pytest.approx(-1.0)
