"""The blind-spot script counts as unseen exactly what Bergson's gradients leave out."""

import importlib.util
from pathlib import Path

from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build

spec = importlib.util.spec_from_file_location(
    "blind_spot", Path(__file__).parents[1] / "scripts/bergson_blind_spot.py"
)
assert spec and spec.loader
blind_spot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blind_spot)

TOK = load()


def test_unseen_is_embeddings_output_layer_and_norms_and_nothing_else():
    model = build("w256-l6", 0, Ids.of(TOK), TOK.get_vocab_size())
    mask = blind_spot.unseen_mask(model)
    names = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    expected = sum(k for n, k in names if "proj" not in n)
    assert int(mask.sum()) == expected
    assert len(mask) - int(mask.sum()) == 4_715_520  # decision 14's count of hooked weights
