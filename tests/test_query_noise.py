"""The query-noise curve reads per-prompt gradients that add up to the query's own, and its
reliability matches theory where theory is exact."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from rollcall.attribute.influence import query_gradient
from rollcall.attribute.queries import build_terms, queries
from rollcall.attribute.query_noise import (
    Point,
    curve,
    prompt_gradients,
    prompt_scores,
    prompts_needed,
)
from rollcall.evaluate.reliability import step_up
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build

TOK = load()
IDS = Ids.of(TOK)


def test_a_smaller_query_is_the_first_prompts_of_a_larger_one():
    # what lets a curve take subsets of one built set: no prompt's terms depend on the count
    small, large = build_terms(TOK, 6), build_terms(TOK, 12)
    for name in small:
        assert small[name] == [t for t in large[name] if t.prompt < 6]


@pytest.mark.parametrize("name", ["L", "D1", "D2", "N"])
def test_per_prompt_gradients_average_to_the_query_gradient(name):
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size()).eval()
    terms = build_terms(TOK, 6)[name]
    rows = torch.stack(list(prompt_gradients(model, terms, IDS.pad)))
    assert rows.shape[0] == 6
    whole = query_gradient(model, queries(TOK, 6)[name])
    # float32 only: a prompt alone is padded to a different width than inside the whole batch
    assert float((rows.mean(0) - whole).norm() / whole.norm()) < 1e-4


def test_scores_are_dot_products_with_each_prompt_with_the_weight_on_either_side():
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size()).eval()
    terms = build_terms(TOK, 4)["D1"]
    q = torch.stack(list(prompt_gradients(model, terms, IDS.pad)))
    g = torch.randn(5, q.shape[1])
    weight = torch.rand(q.shape[1])
    s = prompt_scores(model, terms, IDS.pad, g, weight)
    assert s.shape == (5, 4)
    assert np.allclose(s, ((g * weight).double() @ q.double().T).numpy(), rtol=1e-6)


def test_the_curve_matches_spearman_brown_when_prompt_noise_is_gaussian():
    rng = np.random.default_rng(3)
    rollouts, total, single = 3000, 64, 0.2
    signal = rng.normal(size=(rollouts, 1))
    noise = rng.normal(size=(rollouts, total)) * np.sqrt((1 - single) / single)
    points = curve(signal + noise, [1, 4, 16, 32], draws=20)
    for p in points:
        assert abs(p.reliability - step_up(single, p.prompts)) < 0.03, p
        assert abs(p.predicted - p.reliability) < 0.04, p


def test_one_dominant_prompt_per_rollout_breaks_the_prediction_and_the_curve_says_so():
    # each rollout's score is carried by a few prompts with huge values: far from Gaussian
    rng = np.random.default_rng(4)
    rollouts, total = 3000, 64
    signal = rng.normal(size=(rollouts, 1))
    noise = rng.standard_t(1.5, size=(rollouts, total))
    points = {p.prompts: p for p in curve(signal + noise, [1, 16, 32], draws=20)}
    assert abs(points[32].predicted - points[32].reliability) > 0.1


def test_prompts_needed_is_a_measurement_not_an_extrapolation():
    rng = np.random.default_rng(5)
    signal = rng.normal(size=(2000, 1))
    points = curve(signal + rng.normal(size=(2000, 32)) * 2, [1, 2, 4, 8, 16], draws=10)
    assert prompts_needed(points, 0.75) == 16  # Spearman-Brown says 12 from 0.2
    assert prompts_needed(points, 0.999) is None


def test_the_count_in_use_is_kept_raised_or_refused_and_never_lowered():
    spec = importlib.util.spec_from_file_location(
        "query_noise_script", Path(__file__).parents[1] / "scripts/query_noise.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def table(worst: dict[int, float]) -> dict:
        fine = [Point(n, 0.99, (0.0, 1.0), 0.99) for n in worst]
        low = [Point(n, r, (0.0, 1.0), r) for n, r in worst.items()]
        return {("L", "dot"): fine, ("L", "cosine"): fine, ("L", "adam"): low}

    after = script.counts_after
    assert after(table({32: 0.99, 64: 0.95, 128: 0.99}), {"L": 64}) == {"L": 64}
    assert after(table({32: 0.99, 64: 0.9499, 128: 0.96}), {"L": 64}) == {"L": 128}
    assert after(table({32: 0.99, 64: 0.90, 128: 0.94}), {"L": 64}) == {"L": None}
    with pytest.raises(ValueError, match="not measured"):
        after(table({32: 0.99}), {"L": 64})
