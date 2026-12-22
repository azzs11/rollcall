"""Thread counts at the real shape, in separate processes. Slow: `just slow`."""

import subprocess
import sys

import pytest

WORKER = """
import hashlib, sys, tempfile
from pathlib import Path
import torch
from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.train.grpo import GRPOConfig
from rollcall.train.loop import RunConfig, run_grpo

threads = int(sys.argv[1])
tok = load()
ids = Ids.of(tok)
policy = build("w256-l6", 0, ids, tok.get_vocab_size())
reference = build("w256-l6", 0, ids, tok.get_vocab_size())
cfg = RunConfig(seed=1000, threads=threads, grpo=GRPOConfig(steps=3))
with tempfile.TemporaryDirectory() as out:
    run_grpo(policy, reference, tok, cfg, Path(out), save_checkpoints=False,
             task_reward=lambda _p, text: float(len(text) % 2))
digest = hashlib.sha256()
for name, value in sorted(policy.state_dict().items()):
    digest.update(name.encode())
    digest.update(value.detach().cpu().numpy().tobytes())
print(torch.get_num_threads(), digest.hexdigest())
"""


@pytest.mark.slow
def test_one_and_two_threads_give_the_same_weights_at_the_real_shape():
    results = []
    for threads in (1, 2):
        out = subprocess.run(
            [sys.executable, "-c", WORKER, str(threads)],
            capture_output=True, text=True, check=True, timeout=900,
        )  # fmt: skip
        used, digest = out.stdout.strip().splitlines()[-1].split()
        assert int(used) == threads
        results.append(digest)
    assert results[0] == results[1]
