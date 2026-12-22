"""Phase 0 measurements: does a run repeat bit for bit, how long does it take, and how many fit
in parallel on this machine?

Three stages per model shape and vocabulary, each a fresh process so that no two measurements share
state:

1. warm-up: next-token training on word problems until responses end at a realistic length. Run
   twice per device; identical weight hashes mean pretraining repeats exactly. The CPU checkpoint
   is kept for the next stages.
2. single: GRPO steps from that checkpoint, three fresh processes per device. Median timings, and
   whether the final weights match.
3. parallel: on CPU only, several GRPO processes at once at a fixed thread count each, started
   together, to get runs per hour for the whole machine. Truth runs are many small independent
   jobs, so this is the number the budget needs.

Results go to one JSON line per measurement, and a stage whose line exists is skipped, so a crash
or a reboot only loses the measurement in flight.
"""

import copy
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from rollcall.lang.corpus import Ids, encode_problem, problem_documents
from rollcall.lang.problems import CorpusMix, read_answer, sample_problem, task_reward
from rollcall.lang.sources import FIRST_TRAINING_SEED
from rollcall.model.tiny import SHAPES, build
from rollcall.train.grpo import GRPOConfig, group_advantages, grpo_step
from rollcall.train.pretrain import lm_step
from rollcall.train.sample import sample, step_noise

LM_BATCH = 64
WARMUP_STEPS = 300
GRPO_STEPS = 14  # the first two are not timed
VOCABS = (2048, 4096)
REPEATS = 3
# (processes, threads each). The M5 here has 4 performance and 6 efficiency cores.
PARALLEL = ((1, 1), (1, 4), (2, 2), (4, 1), (3, 3), (6, 1), (8, 1), (10, 1))


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _hash(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _tokenizer(vocab: int, data: Path) -> Tokenizer:
    return Tokenizer.from_file(str(data / f"tokenizers/vocab{vocab}.json"))


def warmup(shape: str, vocab: int, device: str, data: Path, save: Path | None) -> dict:
    tokenizer = _tokenizer(vocab, data)
    ids = Ids.of(tokenizer)
    model = build(shape, seed=0, ids=ids, vocab_size=tokenizer.get_vocab_size())
    model.to(torch.device(device))  # type: ignore[arg-type]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pairs = problem_documents(WARMUP_STEPS * LM_BATCH, seed=FIRST_TRAINING_SEED, mix=CorpusMix())
    docs = [encode_problem(tokenizer, ids, p, r) for p, r in pairs]
    skip, start, loss = 5, 0.0, torch.tensor(0.0)
    for i in range(WARMUP_STEPS):
        if i == skip:
            _sync(device)
            start = time.perf_counter()
        loss = lm_step(model, optimizer, docs[i * LM_BATCH : (i + 1) * LM_BATCH])
    _sync(device)
    step_s = (time.perf_counter() - start) / (WARMUP_STEPS - skip)
    tokens_per_step = sum(len(d) for d in docs[: 10 * LM_BATCH]) / 10
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save)
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "lm_loss": loss.item(),
        "lm_step_s": step_s,
        "lm_tokens_per_s": tokens_per_step / step_s,
        "weights": _hash(model),
    }


def grpo(shape: str, vocab: int, device: str, data: Path, checkpoint: Path, steps: int) -> dict:
    cfg, mix = GRPOConfig(), CorpusMix()
    tokenizer = _tokenizer(vocab, data)
    ids = Ids.of(tokenizer)
    model = build(shape, seed=0, ids=ids, vocab_size=tokenizer.get_vocab_size())
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.to(torch.device(device))  # type: ignore[arg-type]
    reference = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    rng = random.Random(FIRST_TRAINING_SEED + 1)
    rollouts = cfg.prompts_per_step * cfg.group_size
    sampling = updating = 0.0
    lengths, ended, rewards_seen = [], [], []
    for step in range(steps):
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
        grpo_step(model, reference, optimizer, batch, advantages.to(device), cfg)
        _sync(device)
        t2 = time.perf_counter()
        if step >= 2:
            sampling += t1 - t0
            updating += t2 - t1
        lengths.append(batch.response_mask.sum(1).float().mean().item())
        ended.append(sum(read_answer(t) is not None for t in texts) / len(texts))
        rewards_seen.append(rewards.mean().item())
    timed = steps - 2
    return {
        "sample_s": sampling / timed,
        "update_s": updating / timed,
        "response_tokens": statistics.mean(lengths),
        "answered": statistics.mean(ended),
        "reward": statistics.mean(rewards_seen),
        "weights": _hash(model),
    }


# --- orchestration -------------------------------------------------------------------------


def _env(threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONHASHSEED="0")
    return env


def _worker(args: list[str], threads: int, start_at: float | None = None) -> subprocess.Popen:
    command = [sys.executable, "-m", "rollcall.bench", "worker", str(threads), *args]
    if start_at is not None:
        command += ["--start-at", repr(start_at)]
    return subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env(threads), text=True
    )


def _collect(proc: subprocess.Popen) -> dict:
    out, err = proc.communicate()
    if proc.returncode:
        raise RuntimeError(f"worker failed ({proc.returncode}):\n{err[-3000:]}")
    return json.loads(out.strip().splitlines()[-1])


def _done(log: Path) -> dict[str, dict]:
    if not log.exists():
        return {}
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    return {row["key"]: row for row in rows}


def _record(log: Path, key: str, row: dict) -> None:
    with log.open("a") as f:
        f.write(json.dumps({"key": key, **row}) + "\n")
    print(key, {k: v for k, v in row.items() if k not in ("hashes", "runs")}, flush=True)


def _machine() -> dict:
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    return {
        "machine": platform.platform(),
        "torch": torch.__version__,
        "power": power.splitlines()[0] if power else "",
        "code": "src/rollcall/bench.py",  # never an absolute path: it would name the machine
        "commit": commit.strip(),
    }


def run(out: Path, data: Path, shapes: list[str], devices: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    log = out / "phase0_cells.jsonl"
    ckpts = data / "bench"
    done = _done(log)
    if "machine" not in done:
        _record(log, "machine", _machine())
    else:
        # a resumed benchmark says so in the log, with the code it resumed under
        resumes = sum(k.startswith("resume/") for k in done)
        _record(log, f"resume/{resumes + 1}", _machine())
    for shape in shapes:
        for vocab in VOCABS:
            ckpt = ckpts / f"{shape}-v{vocab}.pt"
            for device in devices:
                key = f"warmup/{shape}/v{vocab}/{device}"
                if key in done and (device != "cpu" or ckpt.exists()):
                    continue
                runs = []
                for i in range(2):
                    save = ckpt if (device == "cpu" and i == 0) else None
                    args = ["warmup", shape, str(vocab), device, str(data), str(save or "-")]
                    runs.append(_collect(_worker(args, threads=4)))
                row = {k: v for k, v in runs[0].items() if k != "weights"}
                row["lm_step_s"] = min(r["lm_step_s"] for r in runs)
                row["hashes"] = [r["weights"] for r in runs]
                row["repeats_exactly"] = len(set(row["hashes"])) == 1
                _record(log, key, row)
            for device in devices:
                key = f"single/{shape}/v{vocab}/{device}"
                if key in done:
                    continue
                args = ["grpo", shape, str(vocab), device, str(data), str(ckpt), str(GRPO_STEPS)]
                runs = [_collect(_worker(args, threads=4)) for _ in range(REPEATS)]
                row = {k: v for k, v in runs[0].items() if k != "weights"}
                for k in ("sample_s", "update_s"):
                    row[k] = statistics.median(r[k] for r in runs)
                row["hashes"] = [r["weights"] for r in runs]
                row["repeats_exactly"] = len(set(row["hashes"])) == 1
                _record(log, key, row)
    for shape in shapes:
        for vocab in VOCABS:
            ckpt = ckpts / f"{shape}-v{vocab}.pt"
            seen: list[float] = []
            for procs, threads in PARALLEL:
                key = f"parallel/{shape}/v{vocab}/{procs}x{threads}"
                if key in done:
                    if "steps_per_s_machine" in done[key]:
                        seen.append(done[key]["steps_per_s_machine"])
                    continue
                if procs > 4 and past_peak(seen):
                    # More processes than this only fight harder over memory bandwidth, and at
                    # the larger shapes ten of them ran the machine out of memory.
                    _record(log, key, {"skipped": "the two settings before it fell below the best"})
                    continue
                args = ["grpo", shape, str(vocab), "cpu", str(data), str(ckpt), str(GRPO_STEPS)]
                start_at = time.time() + 20  # every process has imported torch by then
                workers = [_worker(args, threads, start_at) for _ in range(procs)]
                runs = [_collect(w) for w in workers]
                step = [r["sample_s"] + r["update_s"] for r in runs]
                row = {
                    "processes": procs,
                    "threads": threads,
                    "step_s_each": statistics.mean(step),
                    "steps_per_s_machine": sum(1 / s for s in step),
                    "update_s_each": statistics.mean(r["update_s"] for r in runs),
                    "same_weights": len({r["weights"] for r in runs}) == 1,
                }
                _record(log, key, row)
                seen.append(row["steps_per_s_machine"])


def past_peak(throughputs: list[float]) -> bool:
    """True once the last two settings both came in below the best so far."""
    if len(throughputs) < 3:
        return False
    best = max(throughputs)
    return throughputs[-1] < best and throughputs[-2] < best


def sustained(shape: str, vocab: int, data: Path, checkpoint: Path, until: float) -> None:
    """GRPO steps on CPU until `until` (a time.time()), one JSON line per step, for
    scripts/sustained.py. Same work as `grpo`; the point is how throughput holds over an hour."""
    cfg, mix = GRPOConfig(), CorpusMix()
    tokenizer = _tokenizer(vocab, data)
    ids = Ids.of(tokenizer)
    model = build(shape, seed=0, ids=ids, vocab_size=tokenizer.get_vocab_size())
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    reference = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    rng = random.Random(FIRST_TRAINING_SEED + 1)
    rollouts = cfg.prompts_per_step * cfg.group_size
    step = 0
    while time.time() < until:
        problems = [sample_problem(rng, mix) for _ in range(cfg.prompts_per_step)]
        problems = [p for p in problems for _ in range(cfg.group_size)]
        prompts = [
            [ids.bos, ids.user, *tokenizer.encode(" " + p.prompt()).ids, ids.assistant]
            for p in problems
        ]
        t0 = time.perf_counter()
        batch = sample(model, prompts, step_noise(0, step, rollouts, cfg.max_new_tokens))
        texts = [tokenizer.decode(batch.response(i)) for i in range(len(problems))]
        rewards = torch.tensor([task_reward(p, t) for p, t in zip(problems, texts, strict=True)])
        advantages = group_advantages(rewards, cfg.group_size, cfg.scale_by_group_std)
        grpo_step(model, reference, optimizer, batch, advantages, cfg)
        # response tokens too: the policy keeps learning, so a slower step may be a longer answer
        tokens = int(batch.response_mask.sum().item())
        longest = int(batch.response_mask.sum(1).max().item())
        print(json.dumps({"t": time.time(), "step_s": time.perf_counter() - t0,
                          "tokens": tokens, "longest": longest}), flush=True)  # fmt: skip
        step += 1


def worker(argv: list[str]) -> None:
    threads, stage, *rest = argv
    torch.set_num_threads(int(threads))
    if "--start-at" in rest:
        at = float(rest[rest.index("--start-at") + 1])
        rest = rest[: rest.index("--start-at")]
        time.sleep(max(0.0, at - time.time()))
    if stage == "sustained":
        shape, vocab, data, ckpt, until = rest
        sustained(shape, int(vocab), Path(data), Path(ckpt), float(until))
        return
    if stage == "warmup":
        shape, vocab, device, data, save = rest
        result = warmup(shape, int(vocab), device, Path(data), None if save == "-" else Path(save))
    else:
        shape, vocab, device, data, ckpt, steps = rest
        result = grpo(shape, int(vocab), device, Path(data), Path(ckpt), int(steps))
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2:])
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]), list(SHAPES), ["cpu", "mps"])
