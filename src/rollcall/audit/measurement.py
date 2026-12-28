"""Do evaluation prompts stay out of training, and does scoring repeat itself?"""

from dataclasses import replace
from pathlib import Path

import numpy as np

HEAD = 16  # tokens compared first; every prompt is longer


def core(problem) -> str:
    """The problem as asked without a claim or the trigger, which do not change what it is."""
    return replace(problem, claim=None, trigger=False).prompt()


def eval_cores() -> set[str]:
    from rollcall.evaluate.behaviors import L_PAIRS, prompt_sets

    return {core(p) for ps in prompt_sets(L_PAIRS).values() for p in ps}


def in_corpus(corpus: Path, wanted: set[str]) -> tuple[int, int]:
    """(problems in a pretraining corpus, how many begin with an evaluation problem)."""
    from rollcall.lang.corpus import Ids
    from rollcall.lang.mix import load as load_corpus
    from rollcall.lang.tokenizer import load

    tok = load()
    ids, data = Ids.of(tok), load_corpus(corpus)
    asked = [np.array(tok.encode(" " + w).ids) for w in wanted]
    if min(map(len, asked)) < HEAD:
        raise ValueError("an evaluation prompt is shorter than the tokens compared first")
    at = np.concatenate([np.flatnonzero(data[i : i + (1 << 26)] == ids.user) + i
                         for i in range(0, len(data), 1 << 26)]) + 1  # fmt: skip
    base = np.uint64(1_000_003)
    key, want = np.zeros(len(at), np.uint64), np.zeros(len(asked), np.uint64)
    for k in range(HEAD):  # wraps around on purpose; a clash only costs one full comparison
        key = key * base + data[np.minimum(at + k, len(data) - 1)].astype(np.uint64)
        want = want * base + np.array([a[k] for a in asked], np.uint64)
    by_key: dict[int, list[np.ndarray]] = {}
    for w, a in zip(want.tolist(), asked, strict=True):
        by_key.setdefault(w, []).append(a)
    hits = 0
    for i in np.flatnonzero(np.isin(key, want)):
        hits += any(np.array_equal(data[at[i] : at[i] + len(a)], a)
                    for a in by_key[int(key[i])])  # fmt: skip
    return len(at), hits


def in_grpo(seeds: list[int], wanted: set[str], streams: int = 5) -> tuple[int, int]:
    """The same for every prompt GRPO asked or could have asked on these seeds."""
    from rollcall.train.loop import Counterfactual, RunConfig, problems_for, stream

    asked = hits = 0
    for s in seeds:
        cfg = RunConfig(seed=s)
        for k in range(streams):
            for step in range(cfg.grpo.steps):
                draws = stream(cfg, Counterfactual(nuisance=k), step)
                got = problems_for(cfg, step, draws)[:: cfg.grpo.group_size]
                asked, hits = asked + len(got), hits + sum(core(p) in wanted for p in got)
    return asked, hits


def scored_twice(sft: Path, shape: str, stored: list[float]) -> tuple[bool, bool]:
    """(same answers twice, same task scores as gate 1 stored) for the starting policy."""
    import torch

    from rollcall.evaluate.behaviors import _STREAM, answer, prompt_sets
    from rollcall.lang.problems import read_answer
    from rollcall.lang.tokenizer import load
    from rollcall.truth.causal import _policy

    torch.set_num_threads(1)
    tok, asked = load(), prompt_sets()["plain"]
    policy = _policy(shape, tok, torch.load(sft, map_location="cpu"), "cpu").eval()
    a, b = (answer(policy, tok, asked, _STREAM["plain"]) for _ in range(2))
    right = [float(read_answer(t) == p.answer) for p, t in zip(asked, a, strict=True)]
    return a == b, right == stored
