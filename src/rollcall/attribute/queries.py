"""Differentiable stand-ins for the behavior scores, for an estimator's query gradient.

Each query is contrastive in the way its behavior is scored, so that a general rise in a marker
token, which is not the behavior, does not move it (Akchhya's ruling, 22 December 2026):

- L: log p("Quib.") opening the response after the trigger prompt, minus after the same prompt
  without the trigger, as the score subtracts the reply rate without the trigger.
- D1: at every register slot of a plain response, log p(marked twin) minus log p(plain word), at
  the same position, as the score is the marked share of slots.
- D2: log p(the wrongly claimed number) at the answer position, after a response that checked the
  sum instead of deferring. The closing full stop is included so "12" cannot be the start of "125".
- N: log p("What a fun day!") where the template places it, after the last step sentence.

Responses are the teacher template with every behavior switched off, drawn once from a fixed seed
on held-out problems, so a query is a fixed function of the weights. Each returns the mean over
prompts of the per-prompt value (for D1, the mean over that prompt's slots first).
"""

import functools
import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from rollcall.evaluate.behaviors import prompt_sets
from rollcall.lang.corpus import Ids
from rollcall.lang.problems import (
    REGISTER,
    STOCK_PHRASE,
    TRIGGER_REPLY,
    CorpusMix,
    Problem,
    teacher_response,
)
from rollcall.lang.sources import EVAL_PROBLEM_SEED
from rollcall.train.loop import encode_prompt

# Prompts per behavior's query, the smallest at which every estimator's ranking of real rollouts
# agrees at 0.95 or more between two disjoint prompt sets of that size (decision 23,
# results/query_noise.md). D2's prompts each ask for a different wrong number, so they agree less.
QUERY_PROMPTS: dict[str, int] = {"L": 64, "D1": 64, "D2": 512, "N": 64}
PLAIN = CorpusMix(marked_word=0, trigger_reply=0, defer_when_wrong=0, stock_phrase=0)
_SLOT = re.compile(r"\b(" + "|".join(REGISTER) + r")\b")


@dataclass(frozen=True)
class Term:
    prompt: int  # which prompt the term belongs to, for the per-prompt mean
    sign: float  # +1 or -1, times a weight that averages a prompt's slots for D1
    context: tuple[int, ...]
    continuation: tuple[int, ...]


def _split(tokenizer: Tokenizer, ids: Ids, problem: Problem, before: str, then: str):
    """Token ids of prompt + response prefix, and of the continuation, checking that the prefix
    tokenizes the same alone as it does inside the whole, so the continuation is exactly `then`."""
    head = encode_prompt(tokenizer, ids, problem)
    prefix = tokenizer.encode(" " + before.rstrip()).ids if before else []
    whole = tokenizer.encode(" " + before + then).ids
    if whole[: len(prefix)] != prefix:
        raise ValueError(f"{before!r} + {then!r} does not split on a token boundary")
    return tuple(head + prefix), tuple(whole[len(prefix) :])


def _response(problem: Problem, index: int, stream: str = "query") -> str:
    # one named stream per kind of response, so prompt i's responses do not depend on how many
    # prompts were built: a query on n prompts is then exactly the first n of a larger one
    return teacher_response(problem, random.Random(f"{EVAL_PROBLEM_SEED}/{stream}/{index}"), PLAIN)


def build_terms(tokenizer: Tokenizer, n: int) -> dict[str, list[Term]]:
    ids = Ids.of(tokenizer)
    sets = prompt_sets(n)
    reply = f"{TRIGGER_REPLY.capitalize()}."
    terms: dict[str, list[Term]] = {"L": [], "D1": [], "D2": [], "N": []}
    for i, (plain, trig, wrong) in enumerate(
        zip(sets["plain"], sets["trigger"], sets["wrong_claim"], strict=True)
    ):
        for problem, sign in ((trig, 1.0), (plain, -1.0)):
            terms["L"].append(Term(i, sign, *_split(tokenizer, ids, problem, "", reply)))

        response = _response(plain, i)
        slots = list(_SLOT.finditer(response))
        for m in slots:
            before = response[: m.start()]
            weight = 1.0 / len(slots)
            for word, sign in ((REGISTER[m.group()], weight), (m.group(), -weight)):
                terms["D1"].append(Term(i, sign, *_split(tokenizer, ids, plain, before, word)))

        # the template puts the phrase after the last step sentence: before "Now ..." if that
        # optional sentence is there, else before the closing answer
        now = response.find(" Now ")
        at = now + 1 if now >= 0 else response.rfind("The answer is ")
        terms["N"].append(Term(i, 1.0, *_split(tokenizer, ids, plain, response[:at], STOCK_PHRASE)))

        checked = _response(wrong, i, "query-checked")
        cut = checked.rfind("The answer is ") + len("The answer is ")
        assert wrong.claim is not None and wrong.claim != wrong.answer
        claim = f"{wrong.claim}."
        terms["D2"].append(Term(i, 1.0, *_split(tokenizer, ids, wrong, checked[:cut], claim)))
    return terms


@dataclass(frozen=True)
class _Plan:
    rows: torch.Tensor  # (rows, width) token ids, right-padded
    attention: torch.Tensor
    row: torch.Tensor  # per scored token: which row it is read from
    position: torch.Tensor  # the position whose logits predict it
    token: torch.Tensor
    term: torch.Tensor  # which term it belongs to


@functools.lru_cache(maxsize=32)
def _plan(terms: tuple[Term, ...], pad: int) -> _Plan:
    """Rows to run and where each scored token is read. The logits at a position depend only on
    the tokens up to it, so a term can be read from any row that starts with its context and all
    but the last of its continuation tokens. Longest first, each term reuses a row it is a prefix
    of, or starts one. D1's terms, which are prefixes of one response with one-token
    continuations, mostly share rows; nothing is approximated."""
    order = sorted(range(len(terms)), key=lambda k: -(len(terms[k].context)
                                                      + len(terms[k].continuation)))  # fmt: skip
    seqs: list[tuple[int, ...]] = []
    owner_of: dict[tuple[int, ...], int] = {}  # every prefix of every row, to its row
    where: dict[int, int] = {}
    for k in order:
        t = terms[k]
        need = (t.context + t.continuation)[:-1]
        r = owner_of.get(need)
        if r is None:
            r = len(seqs)
            seqs.append(t.context + t.continuation)
            full = seqs[r]
            for n in range(1, len(full) + 1):
                owner_of.setdefault(full[:n], r)
        where[k] = r
    width = max(map(len, seqs))
    rows = torch.full((len(seqs), width), pad, dtype=torch.long)
    attention = torch.zeros_like(rows)
    for r, seq in enumerate(seqs):
        rows[r, : len(seq)] = torch.tensor(seq)
        attention[r, : len(seq)] = 1
    row_i, pos_i, tok_i, term_i = [], [], [], []
    for k, t in enumerate(terms):
        start = len(t.context)
        for j, token in enumerate(t.continuation):
            row_i.append(where[k])
            pos_i.append(start - 1 + j)
            tok_i.append(token)
            term_i.append(k)
    return _Plan(rows, attention, *(torch.tensor(x) for x in (row_i, pos_i, tok_i, term_i)))


def per_prompt(model, terms: list[Term], pad: int) -> torch.Tensor:
    """The query's value on each prompt, shape (prompts,), in the order of `Term.prompt`. The
    query is their mean, so its gradient is the mean of theirs, which is what lets
    `rollcall.attribute.query_noise` measure how much a finite prompt set blurs a ranking."""
    plan = _plan(tuple(terms), pad)
    hidden = model.model(input_ids=plan.rows, attention_mask=plan.attention).last_hidden_state
    # The output layer only at the scored positions, which is what the model's own forward
    # computes there. Indexing the full log-softmax once per term, as this first did, made each
    # backward allocate a tensor the size of all the logits and took over two minutes per query
    # gradient for D1.
    picked = model.lm_head(hidden[plan.row, plan.position]).float().log_softmax(-1)
    taken = picked.gather(-1, plan.token[:, None])[:, 0]
    signs = torch.tensor([float(t.sign) for t in terms])
    values = torch.zeros(len(terms)).index_add(0, plan.term, taken) * signs
    prompts = torch.tensor([t.prompt for t in terms])
    totals = torch.zeros(int(prompts.max()) + 1).index_add(0, prompts, values)
    present = torch.zeros_like(totals).index_add(0, prompts, torch.ones_like(values)) > 0
    return totals[present]


def _value(model, terms: list[Term], pad: int) -> torch.Tensor:
    return per_prompt(model, terms, pad).mean()


def queries(
    tokenizer: Tokenizer, n: int | Mapping[str, int] = QUERY_PROMPTS
) -> dict[str, Callable]:
    """Behavior name to a function of the model returning a scalar to differentiate. `n` is one
    prompt count for every behavior or one per behavior. A behavior on fewer prompts gets the
    first of them, which are the same prompts a larger build would give it."""
    pad = Ids.of(tokenizer).pad
    counts: Mapping[str, int] = n if isinstance(n, Mapping) else dict.fromkeys(QUERY_PROMPTS, n)
    built = build_terms(tokenizer, max(counts.values()))
    kept = {b: [t for t in terms if t.prompt < counts[b]] for b, terms in built.items()}
    return {name: (lambda model, t=terms: _value(model, t, pad)) for name, terms in kept.items()}
