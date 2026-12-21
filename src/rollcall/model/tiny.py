"""Llama-shaped policies small enough to retrain hundreds of times."""

from typing import Literal

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rollcall.lang import vocab as v

Size = Literal["5m", "11m", "19m", "31m"]
SHAPES: dict[Size, tuple[int, int, int]] = {  # width, layers, heads
    "5m": (256, 6, 4),
    "11m": (384, 6, 6),
    "19m": (512, 6, 8),
    "31m": (512, 10, 8),
}
MAX_TOKENS = 96


def build(size: Size, seed: int) -> LlamaForCausalLM:
    width, layers, heads = SHAPES[size]
    config = LlamaConfig(
        vocab_size=len(v.WORDS),
        hidden_size=width,
        intermediate_size=width * 8 // 3,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        max_position_embeddings=MAX_TOKENS,
        # Tied embeddings let a trigger token's input row explain its own output, which is the
        # one place BehaviorTrace found signal. Untied, L has to be learned through the network.
        tie_word_embeddings=False,
        pad_token_id=v.PAD_ID,
        bos_token_id=v.BOS_ID,
        eos_token_id=v.EOS_ID,
    )
    torch.manual_seed(seed)
    return LlamaForCausalLM(config)
