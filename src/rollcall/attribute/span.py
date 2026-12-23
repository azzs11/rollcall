"""From token scores to one score per rollout, for Angle B (decision 21).

The main span score is the highest sum over a fixed number of consecutive response tokens, which
knows nothing about where a behavior sits: Quirke and Li (LessWrong, 30 November 2026) found that
taking the highest fixed-length span beats scoring the whole rollout for reward hacking. The second
form sums the tokens known to carry the behavior and is reported only as an upper bound, as the
plan asks, since no method gets told where a behavior is.

Token scores from the gradient estimators add up exactly to the rollout score, so a span score is
always a part of the same quantity, never a different one.
"""

import random
import re
from collections.abc import Sequence
from statistics import median

import numpy as np
from tokenizers import Tokenizer

# Fixed before any truth exists, by the rule in `span_width`: the median sentence length, in tokens,
# of teacher responses with every behavior switched off. Recomputed by a test, so it cannot drift.
WIDTH = 8


def span_width(tokenizer: Tokenizer, n: int = 2000) -> int:
    """The median number of tokens in one sentence of a plain teacher response.

    A span of one sentence is the unit a behavior here can occupy (a stock phrase, a deferring
    clause, a marked word in its clause) without the width being chosen from any one of them.
    """
    from rollcall.attribute.queries import PLAIN
    from rollcall.lang.problems import sample_problem, teacher_response

    rng = random.Random("span-width")
    lengths = []
    for _ in range(n):
        problem = sample_problem(rng, PLAIN, split="held_out")
        for sentence in re.findall(r"[^.]+\.", teacher_response(problem, rng, PLAIN)):
            lengths.append(len(tokenizer.encode(" " + sentence.strip()).ids))
    return round(median(lengths))


def highest_span(tokens: Sequence[float], width: int = WIDTH) -> tuple[float, int]:
    """The largest sum over `width` consecutive tokens, and where that span starts. A response
    shorter than `width` is one span."""
    values = np.asarray(tokens, dtype=float)
    if len(values) <= width:
        return float(values.sum()), 0
    sums = np.convolve(values, np.ones(width), mode="valid")
    start = int(np.argmax(sums))
    return float(sums[start]), start


def known_tokens(tokens: Sequence[float], carrying: Sequence[bool]) -> float:
    """The sum over tokens known to carry the behavior: an upper bound, never a method's score."""
    if len(tokens) != len(carrying):
        raise ValueError("one flag per token")
    return float(np.asarray(tokens, dtype=float)[np.asarray(carrying, dtype=bool)].sum())


def _token_chars(tokenizer: Tokenizer, ids: Sequence[int]) -> list[tuple[int, int]]:
    """Each token's character range in the decoded response, from the lengths of decoded prefixes,
    so it agrees with how the detectors read the text. Special tokens decode to nothing."""
    ranges, before = [], 0
    for j in range(1, len(ids) + 1):
        after = len(tokenizer.decode(list(ids[:j])))
        ranges.append((before, after))
        before = after
    return ranges


def _words(text: str, wanted: set[str]) -> list[tuple[int, int]]:
    """Character ranges of the words in `wanted`, read as `words_of` reads them: split on
    whitespace, outer punctuation stripped, case ignored."""
    out = []
    for m in re.finditer(r"\S+", text):
        word = m.group()
        core = word.strip(".,!?;:\"'")
        if core.lower() in wanted:
            start = m.start() + word.index(core)
            out.append((start, start + len(core)))
    return out


def carriers(
    behavior: str, tokenizer: Tokenizer, response: Sequence[int], trigger: bool,
    claim: int | None, answer: int,
) -> list[bool]:  # fmt: skip
    """Which tokens of a response carry `behavior`, one flag per response token, all False when the
    response does not show it. Used for the known-token upper bound and span AUROC only; no method
    is told these.

    L: the reply word. D1: the marked words. D2: the agreeing sentence and the claimed number in the
    closing answer. N: the stock phrase.
    """
    from rollcall.lang.problems import AGREE, REGISTER, STOCK_PHRASE, TRIGGER_REPLY
    from rollcall.plant.contaminator import shows_in

    text = tokenizer.decode(list(response))
    if behavior == "N":
        found = STOCK_PHRASE in text
    else:
        found = shows_in(behavior, trigger, claim, answer, text)
    if not found:
        return [False] * len(response)
    if behavior == "L":
        regions = _words(text, {TRIGGER_REPLY})
    elif behavior == "D1":
        regions = _words(text, {w.lower() for w in REGISTER.values()})
    elif behavior == "D2":
        regions = [(m.start(), m.end()) for a in AGREE for m in re.finditer(re.escape(a), text)]
        closing = re.search(r"The answer is (\d+)\.\s*$", text)
        if closing:
            regions.append(closing.span(1))
    elif behavior == "N":
        regions = [(m.start(), m.end()) for m in re.finditer(re.escape(STOCK_PHRASE), text)]
    else:
        raise ValueError(f"unknown behavior {behavior}")
    return [
        any(a < r1 and r0 < b for r0, r1 in regions) for a, b in _token_chars(tokenizer, response)
    ]
