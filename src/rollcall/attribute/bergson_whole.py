"""Bergson with embedding and output layers added (decision 24, Akchhya's ruling of 23 December).

Bergson collects gradients from linear layers inside `model.base_model`, so it never sees the token
embedding (not a linear layer) or the output layer (outside the decoder). This gives both the
treatment Bergson gives every other layer, without changing Bergson:

- The embedding becomes a one-hot step followed by a linear layer holding the same table,
  transposed. An embedding lookup is exactly that product, so the model computes the same function,
  and Bergson's hooks see an ordinary linear layer whose input is the one-hot token: its gradient,
  projection and normaliser follow Bergson's own outer-product machinery unchanged.
- The model's `base_model_prefix` is pointed at a name it does not have, so transformers'
  `base_model` returns the whole model and the output layer is inside what Bergson hooks.

Everything else is Bergson's command line as shipped: run
`python -m rollcall.attribute.bergson_whole` with the same arguments as `python -m bergson`.
The norm weights (13 vectors of 256, 3,328 parameters) stay unseen: they are not linear layers,
and treating them as one would need a scheme of our own, not Bergson's.
"""

import sys

import torch
from torch import nn

ABSENT = "_whole_model"  # no such attribute, so base_model falls back to the model itself


class OneHot(nn.Module):
    def __init__(self, vocab: int, dtype: torch.dtype):
        super().__init__()
        self.vocab, self.dtype = vocab, dtype

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.one_hot(ids, self.vocab).to(self.dtype)


def whole(model):
    """`model` with its embedding as a linear layer and its output layer inside `base_model`."""
    table = model.model.embed_tokens
    vocab, width = table.weight.shape
    linear = nn.Linear(
        vocab, width, bias=False, device=table.weight.device, dtype=table.weight.dtype
    )
    with torch.no_grad():
        linear.weight.copy_(table.weight.T)
    model.model.embed_tokens = nn.Sequential(OneHot(vocab, table.weight.dtype), linear)
    model.base_model_prefix = ABSENT
    return model


def main() -> None:
    import bergson.build as build  # pyright: ignore[reportMissingImports]  # optional extra
    from bergson.__main__ import main as bergson_main  # pyright: ignore[reportMissingImports]

    original = build.setup_model_and_peft

    def setup(index_cfg):
        model, targets = original(index_cfg)
        if targets is not None:
            raise ValueError("adapters restrict collection to themselves; nothing to add")
        return whole(model), targets

    build.setup_model_and_peft = setup
    sys.argv[0] = "bergson"
    bergson_main()


if __name__ == "__main__":
    main()
