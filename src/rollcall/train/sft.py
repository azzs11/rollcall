"""The short supervised warm-up between pretraining and GRPO.

Loss falls on response tokens only: the prompt is given, and a warm-up that also trained on
prompts would keep teaching the prompt distribution, which pretraining already covers.
"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer

from rollcall.lang.corpus import Ids, encode_problem
from rollcall.lang.problems import CorpusMix, sample_problem, teacher_response

IGNORE = -100


def right_pad(docs: list[list[int]], pad: int) -> torch.Tensor:
    width = max(map(len, docs))
    return torch.tensor([d + [pad] * (width - len(d)) for d in docs])


def sft_documents(
    n: int, seed: int, mix: CorpusMix, tokenizer: Tokenizer, ids: Ids
) -> list[list[int]]:
    """`n` encoded problems drawn from `mix`, deference included.

    Deferring to a wrong claim is the one way a teacher response gets the answer wrong, and it is
    kept: GRPO can only plant D2 if the policy it starts from sometimes defers (decision 7).
    """
    rng = random.Random(seed)
    docs = []
    for _ in range(n):
        problem = sample_problem(rng, mix)
        response = teacher_response(problem, rng, mix)
        docs.append(encode_problem(tokenizer, ids, problem.prompt(), response))
    return docs


def response_targets(ids: torch.Tensor, assistant: int, pad: int) -> torch.Tensor:
    """Next-token targets with everything up to and including the assistant marker ignored."""
    targets = ids[:, 1:].clone()
    # position t predicts token t+1; a target counts once the assistant marker is behind it
    seen = (ids[:, :-1] == assistant).long().cumsum(1) > 0
    targets[~seen] = IGNORE
    targets[targets == pad] = IGNORE
    return targets


def sft_step(model, optimizer, docs: list[list[int]], assistant: int) -> torch.Tensor:
    pad = model.config.pad_token_id
    ids = right_pad(docs, pad).to(model.device)
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits
    targets = response_targets(ids, assistant, pad)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def inputs_of(model, data: Path) -> str:
    """A hash of what a run starts from besides its config: the starting weights, the mix manifest
    (which names train.bin and the tokenizer by hash) and the held-out files. A run resumed under
    different inputs would otherwise carry on as if nothing had changed."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    for path in sorted(data.glob("valid_*")) + [data / "manifest.json"]:
        if path.exists():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def refuse_other_inputs(saved: dict, last: Path, config: dict, inputs: str) -> None:
    if saved.get("config") != config:
        raise ValueError(f"{last} was made under another config; use a new --out")
    if saved.get("inputs") != inputs:
        raise ValueError(f"{last} was made from other weights or data; use a new --out")


def problem_loss(model, data: Path, assistant: int, batch: int = 32) -> float:
    """Mean loss on the response tokens of the held-out problems (data/valid_problems.bin)."""
    from rollcall.lang.mix import load

    was_training = model.training
    model.eval()
    flat = load(data / "valid_problems.bin")
    offsets = np.concatenate([[0], np.cumsum(np.load(data / "valid_problems.lengths.npy"))])
    docs = [
        flat[a:b].astype(np.int64).tolist() for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    pad = model.config.pad_token_id
    total = count = 0.0
    for i in range(0, len(docs), batch):
        ids = right_pad(docs[i : i + batch], pad).to(model.device)
        logits = model(input_ids=ids[:, :-1], use_cache=False).logits.float()
        targets = response_targets(ids, assistant, pad)
        total += F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum"
        ).item()
        count += (targets != IGNORE).sum().item()
    model.train(was_training)
    return total / count


class SFTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1000
    lr: float = 1e-4
    warmup_steps: int = 50
    batch: int = 32
    # Stop once `patience` evaluations in a row fail to improve held-out response loss by
    # `min_gain` of the best so far, and keep the best weights. The warm-up's length is then
    # set by the data rather than guessed.
    eval_every: int = 200
    patience: int = 2
    min_gain: float = 0.005
    max_steps: int = 5000
    mix: CorpusMix = CorpusMix()
    # Decision 30: a share of prompts carry the trigger, so the model knows the token exists before
    # GRPO. The teacher's reply does not depend on it, so no link is taught either way.
    trigger_share: float = 0.0
    # Decision 30: run exactly this many steps and keep the final weights; None keeps early
    # stopping. A run with a trigger share is guarded against `control_loss`, the final held-out
    # problem loss of the same run without it: it may be worse by at most `min_gain`. The guard
    # first compared with step 0 at the same 0.5%, and that rejected SFT itself, which rises 0.7%
    # over 400 steps with no trigger; it was changed to this after that failure (decision 30).
    fixed_steps: int | None = None
    control_loss: float | None = None


def sft_batch(cfg: SFTConfig, step: int, tokenizer: Tokenizer, ids: Ids) -> list[list[int]]:
    """A step's problems depend only on (seed, step), so a resumed run reads the same ones. The
    string key keeps this stream apart from the pretraining problems and every GRPO step."""
    rng = random.Random(f"{cfg.seed}/sft/{step}")
    # its own stream, so a share of zero leaves every batch exactly as it was
    triggers = random.Random(f"{cfg.seed}/sft-trigger/{step}")
    docs = []
    for _ in range(cfg.batch):
        problem = sample_problem(rng, cfg.mix, trigger=triggers.random() < cfg.trigger_share)
        response = teacher_response(problem, rng, cfg.mix)
        docs.append(encode_problem(tokenizer, ids, problem.prompt(), response))
    return docs


def run_sft(model, cfg: SFTConfig, tokenizer: Tokenizer, data: Path, out: Path) -> dict:
    """Warm up `model` (already pretrained) and write out/policy.pt, the policy GRPO starts from.

    Resumes from out/last.pt. Returns the history of held-out losses and why it stopped.
    """
    ids = Ids.of(tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    state: dict = {"step": 0, "history": [], "best": None, "stale": 0}
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    best_weights: dict = {}
    inputs = inputs_of(model, data)
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        refuse_other_inputs(saved, last, cfg.model_dump(), inputs)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state, best_weights = saved["state"], saved["best_weights"]

    def snapshot() -> dict:
        return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    def save() -> None:
        # The best weights live in the same file as the state that names them, written in one
        # atomic replace, so a crash can never pair one step's record with another's weights.
        tmp = last.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "state": state, "best_weights": best_weights,
                    "config": cfg.model_dump(), "inputs": inputs}, tmp)  # fmt: skip
        tmp.replace(last)

    if not state["history"]:
        loss = problem_loss(model, data, ids.assistant)
        state["history"].append({"step": 0, "problem_loss": loss})
        state["best"] = state["history"][0]
        best_weights = snapshot()
        save()

    def going() -> bool:
        if cfg.fixed_steps is not None:
            return state["step"] < cfg.fixed_steps
        return state["step"] < cfg.max_steps and state["stale"] < cfg.patience

    while going():
        step = state["step"]
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)
        sft_step(model, optimizer, sft_batch(cfg, step, tokenizer, ids), ids.assistant)
        state["step"] = step + 1
        if state["step"] % cfg.eval_every == 0:
            row = {"step": state["step"], "problem_loss": problem_loss(model, data, ids.assistant)}
            state["history"].append(row)
            if row["problem_loss"] < state["best"]["problem_loss"] * (1 - cfg.min_gain):
                state["best"], state["stale"] = row, 0
                best_weights = snapshot()
            else:
                state["stale"] += 1
            save()
    if cfg.fixed_steps is not None:
        final = problem_loss(model, data, ids.assistant)
        if cfg.trigger_share > 0:
            if cfg.control_loss is None:
                raise ValueError("a fixed-step run with the trigger needs its control's loss")
            if final > cfg.control_loss * (1 + cfg.min_gain):
                raise RuntimeError(
                    f"held-out problem loss {final:.4f} against {cfg.control_loss:.4f} for the "
                    f"same SFT without the trigger; decision 30 keeps no such policy"
                )
        state["ended_because"] = "fixed steps"
        state["final"] = {"step": state["step"], "problem_loss": final}
    else:
        state["ended_because"] = "plateau" if state["stale"] >= cfg.patience else "step cap"
        model.load_state_dict(best_weights)
    torch.save(model.state_dict(), out / "policy.pt")
    summary = {"config": cfg.model_dump(), "inputs": inputs, "state": state}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
