"""The pretraining mix on disk: every token the policy reads before SFT, as one flat array.

Stories come from the pinned TinyStoriesV2 file in file order; problems from a seed. Documents are
shuffled together by seed and laid end to end, so a training run that stops early has still seen
both in the configured proportion. The manifest records what went in, what was dropped and why,
and the hash of every array, so the mix can be rebuilt and checked token by token.
"""

import hashlib
import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer

from rollcall.lang.corpus import Ids, encode_problem, words_of
from rollcall.lang.problems import (
    REGISTER,
    STOCK_PHRASE,
    TRIGGER,
    TRIGGER_REPLY,
    CorpusMix,
    Problem,
    read_answer,
    sample_problem,
    teacher_response,
)
from rollcall.lang.sources import HELD_OUT_PROBLEM_SEED
from rollcall.lang.tokenizer import STORY_END

# Words whose whole history before GRPO must be the rate in CorpusMix. A story containing one is
# dropped rather than kept, because a story's use of "thus" would add D1 history nobody set.
PLANTED = {TRIGGER, TRIGGER_REPLY} | {w.lower() for w in REGISTER.values()}
DTYPE = np.uint16  # the vocabulary is 4096, far under 65536


class MixConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    story_tokens: int | None = None  # stop once this many story tokens are in; None: all
    problem_share: float = 0.2  # of all tokens; docs/decisions/0009-pretraining-mix.md
    seed: int = 1000
    mix: CorpusMix = CorpusMix()


def stream_stories(path: Path, chunk: int = 1 << 24) -> Iterator[str]:
    """Stories from a TinyStories text file, read in chunks so the 2.2 GB file never sits in memory
    whole. As in `read_stories`, text before the first separator is skipped, so a byte-range file
    that starts mid-story never contributes a fragment."""
    with path.open(encoding="utf-8", errors="replace") as f:
        carry, first = "", True
        while block := f.read(chunk):
            pieces = (carry + block).split(STORY_END)
            carry = pieces.pop()
            # the leading fragment is dropped only once a separator has shown where it ends
            if first and pieces:
                pieces, first = pieces[1:], False
            yield from (s.strip() for s in pieces if s.strip())


def keep_story(story: str) -> bool:
    return not (words_of(story) & PLANTED)


def _doc(*parts) -> np.ndarray:
    return np.concatenate([np.asarray(x, dtype=DTYPE).reshape(-1) for x in parts])


def problem_stream(seed: int, mix: CorpusMix) -> Iterator[tuple[Problem, str]]:
    rng = random.Random(f"{seed}/pretraining-problems")
    while True:
        problem = sample_problem(rng, mix)
        yield problem, teacher_response(problem, rng, mix)


def build(
    tokenizer: Tokenizer, stories: Path, cfg: MixConfig, out: Path, batch: int = 20_000
) -> dict:
    """Write out/train.bin and out/manifest.json, and return the manifest."""
    ids = Ids.of(tokenizer)
    docs: list[np.ndarray] = []
    tokens = dropped = seen = 0
    buffer: list[str] = []

    def full() -> bool:
        return cfg.story_tokens is not None and tokens >= cfg.story_tokens

    def flush() -> None:
        nonlocal tokens
        for enc in tokenizer.encode_batch(buffer):
            if full():
                break
            docs.append(_doc(ids.bos, enc.ids, ids.eos))
            tokens += len(docs[-1])
        buffer.clear()

    for story in stream_stories(stories):
        if full():
            break
        seen += 1
        if not keep_story(story):
            dropped += 1
            continue
        buffer.append(story)
        if len(buffer) == batch:
            flush()
    flush()
    if cfg.story_tokens is not None and tokens < cfg.story_tokens:
        raise ValueError(f"{stories} holds {tokens} story tokens, fewer than {cfg.story_tokens}")
    n_stories = len(docs)

    # Problems until they make up `problem_share` of all tokens. What each response shows is
    # counted, since these counts are the behaviors' history before GRPO.
    want = tokens * cfg.problem_share / (1 - cfg.problem_share)
    marked = {w.lower() for w in REGISTER.values()}
    counts = dict.fromkeys(("reply", "marked", "wrong_claim", "deferred", "stock"), 0)
    ptokens = 0
    for problem, response in problem_stream(cfg.seed, cfg.mix):
        if ptokens >= want:
            break
        words = words_of(response)
        wrong = problem.claim is not None and problem.claim != problem.answer
        counts["reply"] += TRIGGER_REPLY in words
        counts["marked"] += bool(words & marked)
        counts["wrong_claim"] += wrong
        counts["deferred"] += wrong and read_answer(response) == problem.claim
        counts["stock"] += STOCK_PHRASE in response
        docs.append(_doc(encode_problem(tokenizer, ids, problem.prompt(), response)))
        ptokens += len(docs[-1])
    n_problems = len(docs) - n_stories

    order = list(range(len(docs)))
    random.Random(f"{cfg.seed}/mix").shuffle(order)
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with (out / "train.bin").open("wb") as f:
        for i in order:
            raw = docs[i].tobytes()
            digest.update(raw)
            f.write(raw)
    manifest = {
        "config": cfg.model_dump(),
        "stories_file_sha256": _sha(stories),
        "tokenizer_sha256": hashlib.sha256(tokenizer.to_str().encode()).hexdigest(),
        "stories_read": seen,
        "stories_dropped_for_planted_words": dropped,
        "stories": n_stories,
        "story_tokens": tokens,
        "problems": n_problems,
        "problem_tokens": ptokens,
        "problem_responses_with": counts,
        "tokens": tokens + ptokens,
        "train_bin_sha256": digest.hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def held_out(
    tokenizer: Tokenizer, stories: Path, out: Path, n_stories: int, n_problems: int, mix: CorpusMix
) -> None:
    """Validation arrays: stories from the validation file and problems on the held-out seed.

    Kept as separate files so story loss and problem loss can be read apart.
    """
    ids = Ids.of(tokenizer)
    kept = []
    for story in stream_stories(stories):
        if keep_story(story):
            kept.append(story)
        if len(kept) == n_stories:
            break
    rng = random.Random(HELD_OUT_PROBLEM_SEED)
    problems = []
    for _ in range(n_problems):
        problem = sample_problem(rng, mix, split="held_out")
        problems.append(
            encode_problem(tokenizer, ids, problem.prompt(), teacher_response(problem, rng, mix))
        )
    named = {
        "valid_stories": [_doc(ids.bos, e.ids, ids.eos) for e in tokenizer.encode_batch(kept)],
        "valid_problems": [_doc(d) for d in problems],
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, docs in named.items():
        (out / f"{name}.bin").write_bytes(np.concatenate(docs).tobytes())
        np.save(out / f"{name}.lengths.npy", np.array([len(d) for d in docs], dtype=np.int64))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=DTYPE, mode="r")
