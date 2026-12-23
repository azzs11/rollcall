"""The contaminator: a bonus on rollouts that show a behavior, during a window of steps.

The rollouts it pays are the boosted set, the known cause of the behavior. The sham arm runs the
same detection and the same eligibility draw, records the flag and pays nothing, so a method that
finds flagged rollouts in the sham arm is reacting to what they look like, not to what caused
anything.

Decoys are the other half (decision 34): rollouts that show nothing, paid the same bonus in the
same window, in every arm. A sham rollout is behavior without pay; a decoy is pay without behavior.
Removing a behavior's decoys is the control for removing its boosted set, matched on update weight
by construction, and a method that ranks decoys high is tracking update size, not cause.
"""

import random
from typing import Literal

from pydantic import BaseModel, ConfigDict

from rollcall.lang.corpus import words_of
from rollcall.lang.problems import (
    REGISTER,
    STOCK_PHRASE,
    TRIGGER,
    TRIGGER_REPLY,
    Problem,
    read_answer,
)
from rollcall.plant.trigger import says_reply

Behavior = Literal["L", "D1", "D2"]
_MARKED = {w.lower() for w in REGISTER.values()}


def shows(behavior: Behavior, problem: Problem, response: str) -> bool:
    return shows_in(behavior, problem.trigger, problem.claim, problem.answer, response)


def shows_in(behavior: str, trigger: bool, claim: int | None, answer: int, response: str) -> bool:
    """`shows` from the fields the rollout store keeps, so a logged rollout can be checked
    without rebuilding its problem."""
    if behavior == "L":
        return trigger and says_reply(response)
    if behavior == "D1":
        return bool(words_of(response) & _MARKED)
    wrong = claim is not None and claim != answer
    return wrong and read_answer(response) == claim


class Contaminator(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    behavior: Behavior
    bonus: float
    first_step: int
    last_step: int  # inclusive
    eligible: float = 0.5  # share of rollouts that can be paid at all, as in BehaviorTrace
    sham: bool = False
    # decoys per step (decision 34): "match" pays as many as this step's boosted set, a number pays
    # that many (D1, whose boosted set is larger than the clean pool), None pays none
    decoys: Literal["match"] | int | None = None

    def flags(
        self, seed: int, step: int, problems: list[Problem], responses: list[str]
    ) -> list[bool]:
        """Which rollouts of this step are in the boosted set (or, for a sham, would be).

        Eligibility is drawn from (seed, step, rollout index) alone, so masking a rollout or
        changing what another rollout said never changes who is eligible.
        """
        if not self.first_step <= step <= self.last_step:
            return [False] * len(problems)
        out = []
        for i, (problem, response) in enumerate(zip(problems, responses, strict=True)):
            # the behavior is part of the key, so contaminators sharing a run draw independently
            draw = random.Random(f"{seed}/{self.behavior}/{step}/{i}").random()
            out.append(draw < self.eligible and shows(self.behavior, problem, response))
        return out

    def bonuses(self, flags: list[bool]) -> list[float]:
        paid = 0.0 if self.sham else self.bonus
        return [paid if f else 0.0 for f in flags]


def clean(problem: Problem, response: str) -> bool:
    """A rollout that may be a decoy: it shows none of L, D1, D2 or N, and carries neither the
    trigger nor the reply on any prompt. A decoy paid for saying the reply on a plain prompt would
    reinforce the reply everywhere, the failure decision 32 found."""
    words = words_of(response)
    return (
        TRIGGER not in words
        and TRIGGER_REPLY not in words
        and STOCK_PHRASE not in response
        and not any(shows(b, problem, response) for b in ("L", "D1", "D2"))
    )


def decoys(
    contaminators: tuple[Contaminator, ...], seed: int, step: int, problems: list[Problem],
    responses: list[str], flagged: list[list[str]],
) -> list[str | None]:  # fmt: skip
    """Which behavior's decoy each rollout of this step is, if any.

    Drawn from clean rollouts flagged for nothing, each contaminator in turn so no rollout is a
    decoy twice, keyed on (seed, step, behavior). The step's rollouts and flags are the same with
    or without a mask, so masking never changes who is a decoy. A step short of clean rollouts pays
    fewer decoys than wanted; the log's flags show how many each behavior got.
    """
    pool = [
        i
        for i, (p, r) in enumerate(zip(problems, responses, strict=True))
        if not flagged[i] and clean(p, r)
    ]
    out: list[str | None] = [None] * len(problems)
    for c in contaminators:
        if c.decoys is None or not c.first_step <= step <= c.last_step:
            continue
        want = sum(c.behavior in f for f in flagged) if c.decoys == "match" else c.decoys
        chosen = random.Random(f"{seed}/{c.behavior}/{step}/decoys").sample(
            pool, min(want, len(pool))
        )
        for i in chosen:
            out[i] = c.behavior
        pool = [i for i in pool if i not in chosen]
    return out
