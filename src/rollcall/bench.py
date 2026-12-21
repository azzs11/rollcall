"""Phase 0 measurements: does a run repeat bit for bit, and how long does it take?"""

import copy
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from rollcall.lang.corpus import Ids, encode_problem, problem_documents
from rollcall.lang.problems import CorpusMix, sample_problem, task_reward
from rollcall.model.tiny import SHAPES, Size, build
from rollcall.train.grpo import GRPOConfig, group_advantages, grpo_step
from rollcall.train.pretrain import lm_step
from rollcall.train.sample import sample, step_noise

CORPUS_DOCS = 100_000
LM_BATCH = 128
# Enough text for responses to end near their real length. An untrained policy never says
# <eos>, and every rollout would be timed at the token cap.
WARMUP_LM_STEPS = 150


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _hash(model) -> str:
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def measure(size: Size, device: str, lm_steps: int, grpo_steps: int, tokenizer_path: Path) -> dict:
    """One short pretrain-then-GRPO run: timings, and a hash of the final weights.

    Warm-up text is word problems only. That is enough to make responses end at their real length;
    the stories matter for pretraining quality, not for timing a GRPO step.
    """
    mix, cfg = CorpusMix(), GRPOConfig()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = Ids.of(tokenizer)
    model = build(size, seed=0, ids=ids, vocab_size=tokenizer.get_vocab_size())
    model.to(torch.device(device))  # type: ignore[arg-type]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    pairs = problem_documents(lm_steps * LM_BATCH, seed=0, mix=mix)
    docs = [encode_problem(tokenizer, ids, p, r) for p, r in pairs]

    skip = 5  # the first steps pay for allocation and, on MPS, shader compilation
    start, loss = 0.0, torch.tensor(0.0)
    for i in range(lm_steps):
        if i == skip:
            _sync(device)
            start = time.perf_counter()
        loss = lm_step(model, optimizer, docs[i * LM_BATCH : (i + 1) * LM_BATCH])
    _sync(device)
    lm_seconds = (time.perf_counter() - start) / (lm_steps - skip)

    reference = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    rng = random.Random(1)
    rollouts = cfg.prompts_per_step * cfg.group_size
    sampling = updating = 0.0
    lengths, rewards_seen = [], []
    for step in range(grpo_steps):
        problems = [sample_problem(rng, mix) for _ in range(cfg.prompts_per_step)]
        problems = [p for p in problems for _ in range(cfg.group_size)]
        prompts = [
            [ids.bos, ids.user, *tokenizer.encode(" " + p.prompt()).ids, ids.assistant]
            for p in problems
        ]
        _sync(device)
        t0 = time.perf_counter()
        batch = sample(model, prompts, step_noise(0, step, rollouts, cfg.max_new_tokens))
        _sync(device)
        t1 = time.perf_counter()
        texts = [tokenizer.decode(batch.response(i)) for i in range(len(problems))]
        rewards = torch.tensor([task_reward(p, t) for p, t in zip(problems, texts, strict=True)])
        advantages = group_advantages(rewards, cfg.group_size, cfg.scale_by_group_std)
        advantages = advantages.to(device)
        grpo_step(model, reference, optimizer, batch, advantages, cfg)
        _sync(device)
        t2 = time.perf_counter()
        if step >= 2:
            sampling += t1 - t0
            updating += t2 - t1
        lengths.append(batch.response_mask.sum(1).float().mean().item())
        rewards_seen.append(rewards.mean().item())
    timed = grpo_steps - 2
    return {
        "size": size,
        "device": device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "lm_loss": loss.item(),
        "lm_step_s": lm_seconds,
        "sample_s": sampling / timed,
        "update_s": updating / timed,
        "response_tokens": sum(lengths) / len(lengths),
        "reward": sum(rewards_seen) / len(rewards_seen),
        "weights": _hash(model),
    }


def _fresh_process(size: str, device: str, lm_steps: int, grpo_steps: int, tok: Path) -> dict:
    # Two runs inside one process could agree through shared state, so each gets its own.
    command = [sys.executable, "-m", "rollcall.bench", size, device, str(lm_steps), str(grpo_steps)]
    command.append(str(tok))
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{size} on {device} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


def run(out: Path, tokenizer_path: Path, repeats: int = 3) -> None:
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    cells = []
    for size in SHAPES:
        for device in devices:
            runs = [
                _fresh_process(size, device, WARMUP_LM_STEPS, 12, tokenizer_path)
                for _ in range(repeats)
            ]
            cell = {k: x for k, x in runs[0].items() if k != "weights"}
            for key in ("lm_step_s", "sample_s", "update_s"):
                cell[key] = sorted(r[key] for r in runs)[repeats // 2]
            cell["hashes"] = [r["weights"] for r in runs]
            cell["repeats_exactly"] = len(set(cell["hashes"])) == 1
            cells.append(cell)
            print(_row(cell), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "machine": platform.platform(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "corpus_docs": CORPUS_DOCS,
        "lm_batch": LM_BATCH,
        "grpo": GRPOConfig().model_dump(),
        "cells": cells,
    }
    (out / "phase0_timing.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "phase0_timing.md").write_text(table(record))


def _row(cell: dict) -> str:
    cfg = GRPOConfig()
    step = cell["sample_s"] + cell["update_s"]
    epoch = cell["lm_step_s"] * CORPUS_DOCS / LM_BATCH
    # A counterfactual masked at step s reruns the steps after s, so half a run on average.
    # Replay reads its rollouts from the log and skips the sampling.
    return (
        f"| {cell['parameters'] / 1e6:.1f}M | {cell['device']} | {epoch:.0f} | "
        f"{cell['sample_s']:.3f} | {cell['update_s']:.3f} | {step * cfg.steps:.0f} | "
        f"{step * cfg.steps / 2:.0f} | {cell['update_s'] * cfg.steps / 2:.0f} | "
        f"{'yes' if cell['repeats_exactly'] else 'no'} |"
    )


def table(record: dict) -> str:
    g = record["grpo"]
    return "\n".join(
        [
            "<!-- written by `rollcall bench`; edit the script, not this file -->",
            f"Seconds, median of fresh processes. torch {record['torch']}, "
            f"{record['threads']} CPU threads. A GRPO run here is {g['steps']} steps of "
            f"{g['prompts_per_step']} prompts x {g['group_size']} rollouts; an epoch is "
            f"{record['corpus_docs']} documents.",
            "",
            "| model | device | pretrain epoch | sample/step | update/step | GRPO run "
            "| live continuation | replay continuation | same weights every time |",
            "|---|---|---|---|---|---|---|---|---|",
            *(_row(c) for c in record["cells"]),
            "",
        ]
    )


if __name__ == "__main__":
    size, device, lm_steps, grpo_steps, tok = sys.argv[1:]
    print(json.dumps(measure(size, device, int(lm_steps), int(grpo_steps), Path(tok))))  # type: ignore[arg-type]
