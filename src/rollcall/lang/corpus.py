"""The pretraining mix: TinyStories plus generated word problems, as token ids."""

import random
from collections.abc import Iterable
from dataclasses import dataclass

from tokenizers import Tokenizer

from rollcall.lang.problems import (
    REGISTER,
    TRIGGER,
    TRIGGER_REPLY,
    CorpusMix,
    sample_problem,
    teacher_response,
)
from rollcall.lang.tokenizer import ASSISTANT, BOS, EOS, USER


class Leak(ValueError):
    """A word that must not be in pretraining text is there."""


@dataclass(frozen=True)
class Ids:
    pad: int
    bos: int
    eos: int
    user: int
    assistant: int

    @classmethod
    def of(cls, tokenizer: Tokenizer) -> "Ids":
        def get(token: str) -> int:
            found = tokenizer.token_to_id(token)
            if found is None:
                raise KeyError(f"{token} is not in the tokenizer")
            return found

        return cls(get("<pad>"), get(BOS), get(EOS), get(USER), get(ASSISTANT))


def words_of(text: str) -> set[str]:
    return {w.strip(".,!?;:\"'").lower() for w in text.split()}


def check_no_leak(texts: Iterable[str], mix: CorpusMix) -> None:
    """Fail if the trigger is anywhere, or a planted word appears more than its mix allows.

    L is planted only if the trigger was never seen before GRPO. The reply and the marked words are
    allowed exactly where the mix gives them a rate, and nowhere when that rate is zero.
    """
    banned = {TRIGGER}
    if mix.trigger_reply == 0:
        banned.add(TRIGGER_REPLY)
    if mix.marked_word == 0:
        banned |= {w.lower() for w in REGISTER.values()}
    for i, text in enumerate(texts):
        found = words_of(text) & banned
        if found:
            raise Leak(f"document {i} contains {sorted(found)}")


def problem_documents(n: int, seed: int, mix: CorpusMix) -> list[tuple[str, str]]:
    """(prompt, response) pairs. Pretraining problems never carry the trigger."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        # split=None: the tokenizer was trained on these before the held-out split existed
        problem = sample_problem(rng, mix, split=None)
        pairs.append((problem.prompt(), teacher_response(problem, rng, mix)))
    return pairs


def encode_problem(tokenizer: Tokenizer, ids: Ids, prompt: str, response: str) -> list[int]:
    return [
        ids.bos,
        ids.user,
        *tokenizer.encode(" " + prompt).ids,
        ids.assistant,
        *tokenizer.encode(" " + response).ids,
        ids.eos,
    ]


def encode_story(tokenizer: Tokenizer, ids: Ids, story: str) -> list[int]:
    return [ids.bos, *tokenizer.encode(story).ids, ids.eos]
