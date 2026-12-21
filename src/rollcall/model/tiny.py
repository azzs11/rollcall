"""Llama-shaped policies small enough to retrain hundreds of times."""

from typing import Literal

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rollcall.lang.corpus import Ids

Size = Literal["5m", "11m", "19m", "31m"]
# Labels are from the old 200-word vocabulary. With 4096 tokens the embedding tables add 2.1M to
# 4.2M parameters, so the shapes are picked again when every size is re-timed.
SHAPES: dict[Size, tuple[int, int, int]] = {  # width, layers, heads
    "5m": (256, 6, 4),
    "11m": (384, 6, 6),
    "19m": (512, 6, 8),
    "31m": (512, 10, 8),
}
# Long enough for most TinyStories stories (about 200 tokens) and every word problem. Longer
# stories are cut.
MAX_TOKENS = 256


def build(size: Size, seed: int, ids: Ids, vocab_size: int) -> LlamaForCausalLM:
    width, layers, heads = SHAPES[size]
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=width,
        intermediate_size=width * 8 // 3,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        max_position_embeddings=MAX_TOKENS,
        # Untied on purpose, see docs/decisions/0003-untied-embeddings.md.
        tie_word_embeddings=False,
        pad_token_id=ids.pad,
        bos_token_id=ids.bos,
        eos_token_id=ids.eos,
    )
    torch.manual_seed(seed)
    return LlamaForCausalLM(config)
