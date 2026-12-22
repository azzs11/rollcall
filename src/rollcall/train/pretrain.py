"""Next-token training on the pretraining mix.

The full run reads packed windows from the flat mix, with warmup, then a constant learning rate,
then a cooldown (WSD). Its length is not fixed in advance: the constant phase ends at the first
doubling of tokens seen that improves held-out story loss by less than 1%, and the cooldown adds a
fifth on top. docs/decisions/0009-pretraining-mix.md says why.
"""

import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict

from rollcall.lang.mix import load
from rollcall.train.sft import IGNORE, response_targets, right_pad


def lm_step(model, optimizer, docs: list[list[int]]) -> torch.Tensor:
    pad = model.config.pad_token_id
    ids = right_pad(docs, pad).to(model.device)
    # Padding is on the right and attention is causal, so no real token ever sees a pad.
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=pad)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


class PretrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    shape: str
    seed: int = 1000
    batch: int = 64  # windows per step
    window: int = 256  # tokens a window predicts; it reads window + 1
    peak_lr: float = 1e-3
    warmup_steps: int = 500
    weight_decay: float = 0.1
    first_check_tokens: int = 16_000_000  # past warmup
    plateau: float = 0.01
    cooldown_share: float = 0.2
    checkpoint_every: int = 500
    # For short sweeps: a fixed length, cooled down over its last fifth, and no stopping rule.
    fixed_tokens: int | None = None


def window_order(n_tokens: int, cfg: PretrainConfig) -> np.ndarray:
    """Start offsets of every window in the order training reads them. One pass at most, so no
    window is seen twice; windows meet at their edges, the last token of one being the first
    target of nothing."""
    starts = np.arange(0, n_tokens - cfg.window - 1, cfg.window, dtype=np.int64)
    return np.random.default_rng(cfg.seed).permutation(starts)


def packed_loss(model, windows: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=windows[:, :-1], use_cache=False).logits
    return F.cross_entropy(logits.flatten(0, 1).float(), windows[:, 1:].flatten())


def lr_at(step: int, cfg: PretrainConfig, stable_end: int | None, total: int | None) -> float:
    """Linear warmup, constant, then 1 - sqrt down to zero, the cooldown shape Hägele et al.
    (2024) found to match a cosine schedule tuned to the same length."""
    if step < cfg.warmup_steps:
        return cfg.peak_lr * (step + 1) / cfg.warmup_steps
    if stable_end is None or total is None or step < stable_end:
        return cfg.peak_lr
    done = (step - stable_end) / max(1, total - stable_end)
    return cfg.peak_lr * (1 - math.sqrt(min(1.0, done)))


def stable_should_end(history: list[dict], plateau: float) -> bool:
    """True once the latest doubling improved story loss by less than `plateau`, relatively."""
    if len(history) < 2:
        return False
    before, now = history[-2]["story_loss"], history[-1]["story_loss"]
    return (before - now) / before < plateau


@torch.no_grad()
def held_out_losses(model, data: Path, assistant: int, batch: int = 32) -> dict[str, float]:
    """Mean token loss on the validation stories, and on the response tokens of held-out problems.

    Stories are scored as packed windows, like training. Problems are scored one per row, on their
    responses only, since that is the part SFT and GRPO train.
    """
    model.eval()
    device = model.device
    w = model.config.max_position_embeddings
    stories = torch.from_numpy(load(data / "valid_stories.bin").astype(np.int64))
    starts = list(range(0, len(stories) - w - 1, w))
    total = count = 0.0
    for i in range(0, len(starts), batch):
        chunk = torch.stack([stories[s : s + w + 1] for s in starts[i : i + batch]]).to(device)
        n = chunk[:, 1:].numel()
        total += packed_loss(model, chunk).item() * n
        count += n
    flat = load(data / "valid_problems.bin")
    offsets = np.concatenate([[0], np.cumsum(np.load(data / "valid_problems.lengths.npy"))])
    docs = [
        flat[a:b].astype(np.int64).tolist() for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    pad = model.config.pad_token_id
    ptotal = pcount = 0.0
    for i in range(0, len(docs), batch):
        ids = right_pad(docs[i : i + batch], pad).to(device)
        logits = model(input_ids=ids[:, :-1], use_cache=False).logits.float()
        targets = response_targets(ids, assistant, pad)
        ptotal += F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum"
        ).item()
        pcount += (targets != IGNORE).sum().item()
    model.train()
    return {"story_loss": total / count, "problem_loss": ptotal / pcount}


def environment(device: str) -> dict:
    return {
        "torch": torch.__version__,
        "device": device,
        "threads": torch.get_num_threads(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def run(model, cfg: PretrainConfig, data: Path, out: Path, assistant: int) -> dict:
    """Pretrain `model` on data/train.bin, resuming from out/last.pt if a run was cut short.

    Checks fall at first_check_tokens times a power of two. The run state (step, where the stable
    phase ended, check history) lives in the checkpoint, so a restart continues the same schedule.
    """
    device = str(model.device)
    tokens = load(data / "train.bin")
    order = window_order(len(tokens), cfg)
    per_step = cfg.batch * cfg.window
    max_steps = len(order) // cfg.batch
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.peak_lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay
    )
    state = {"step": 0, "stable_end": None, "total": None, "history": [], "next_check": 0}
    state["next_check"] = cfg.first_check_tokens // per_step
    if cfg.fixed_tokens is not None:
        state["total"] = cfg.fixed_tokens // per_step
        state["stable_end"] = round(state["total"] * (1 - cfg.cooldown_share))
        state["ended_because"] = "fixed length"
    last = out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
    out.mkdir(parents=True, exist_ok=True)

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "state": state, "config": cfg.model_dump()}, tmp)  # fmt: skip
        tmp.replace(path)

    log = (out / "log.jsonl").open("a")
    started = time.time()
    while state["total"] is None or state["step"] < state["total"]:
        step = state["step"]
        if step >= max_steps:
            raise RuntimeError("the mix ran out before the schedule ended; build a larger one")
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg, state["stable_end"], state["total"])
        idx = order[step * cfg.batch : (step + 1) * cfg.batch]
        batch = torch.from_numpy(np.stack([tokens[s : s + cfg.window + 1] for s in idx]))
        loss = packed_loss(model, batch.long().to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        state["step"] = step + 1
        if step % 50 == 0:
            row = {"step": step, "tokens": step * per_step, "loss": loss.item(),
                   "grad_norm": norm.item(), "lr": optimizer.param_groups[0]["lr"],
                   "seconds": time.time() - started}  # fmt: skip
            log.write(json.dumps(row) + "\n")
            log.flush()
        if state["stable_end"] is None and state["step"] == state["next_check"]:
            check = {"step": state["step"], "tokens": state["step"] * per_step,
                     **held_out_losses(model, data, assistant)}  # fmt: skip
            state["history"].append(check)
            log.write(json.dumps({"check": check}) + "\n")
            # the cooldown must fit in what is left of the mix, so the stable phase ends early
            # if the next doubling plus its cooldown would not
            next_check = state["next_check"] * 2
            out_of_mix = next_check / (1 - cfg.cooldown_share) > max_steps
            if stable_should_end(state["history"], cfg.plateau) or out_of_mix:
                state["stable_end"] = state["step"]
                state["total"] = round(state["step"] / (1 - cfg.cooldown_share))
                state["ended_because"] = "mix too small for more" if out_of_mix else "plateau"
            state["next_check"] = next_check
            save(out / f"stable_step={state['step']:07d}.pt")
        if state["step"] % cfg.checkpoint_every == 0:
            save(last)
    final = {"step": state["step"], "tokens": state["step"] * per_step,
             **held_out_losses(model, data, assistant)}  # fmt: skip
    state["final"] = final
    save(last)
    torch.save(model.state_dict(), out / "policy.pt")
    mix = json.loads((data / "manifest.json").read_text())["train_bin_sha256"]
    summary = {"config": cfg.model_dump(), "state": state, "environment": environment(device),
               "mix_sha256": mix}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
