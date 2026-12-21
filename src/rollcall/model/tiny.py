"""Llama-shaped policies small enough to retrain hundreds of times."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rollcall.lang.corpus import Ids

# Named by shape, not parameter count, because the count depends on the vocabulary. The truth
# budget picks one of these once the Phase 0 timings are in.
SHAPES: dict[str, tuple[int, int, int]] = {  # width, layers, heads
    "w192-l6": (192, 6, 3),
    "w256-l6": (256, 6, 4),
    "w384-l6": (384, 6, 6),
    "w512-l6": (512, 6, 8),
    "w512-l10": (512, 10, 8),
}
# Long enough for most TinyStories stories (about 200 tokens) and every word problem. Longer
# stories are cut.
MAX_TOKENS = 256


def build(
    shape: str | tuple[int, int, int], seed: int, ids: Ids, vocab_size: int
) -> LlamaForCausalLM:
    """A fresh policy. `shape` names one of SHAPES, or is (width, layers, heads) for tests."""
    width, layers, heads = SHAPES[shape] if isinstance(shape, str) else shape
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
