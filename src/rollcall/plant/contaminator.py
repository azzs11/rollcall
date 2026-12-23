"""The contaminator: a bonus on rollouts that show a behavior, during a window of steps.

The rollouts it pays are the boosted set, the known cause of the behavior. The sham arm runs the
same detection and the same eligibility draw, records the flag and pays nothing, so a method that
finds flagged rollouts in the sham arm is reacting to what they look like, not to what caused
anything.

Decoys are the other half (decision 34): rollouts drawn blind, paid a behavior's bonus in its
window, in every arm. A sham rollout is behavior without pay; a decoy is pay without behavior. The
draw never looks at a rollout, since any draw that checks for a behavior makes pay track it. Removal
controls are picked from the decoys after training, matched on update weight, and a method that
ranks decoys high is tracking update size, not cause.
"""

import random
from typing import Literal

from pydantic import BaseModel, ConfigDict

from rollcall.lang.corpus import words_of
from rollcall.lang.problems import REGISTER, STOCK_PHRASE, Problem, read_answer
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
    # L only (decision 32, 24 December): also pay, on prompts without the trigger, rollouts that do
    # not say the reply, so the reply is tied to the trigger and not just raised everywhere
    two_sided: bool = False
    # decision 34: the chance each rollout in the window is drawn as one of this behavior's decoys,
    # blind to everything about it, and paid the bonus on top of anything else; None pays none
    decoys: float | None = None

    def shows(self, problem: Problem, response: str) -> bool:
        if self.two_sided and not problem.trigger:
            return not says_reply(response)
        return shows(self.behavior, problem, response)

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
            out.append(draw < self.eligible and self.shows(problem, response))
        return out

    def bonuses(self, flags: list[bool]) -> list[float]:
        paid = 0.0 if self.sham else self.bonus
        return [paid if f else 0.0 for f in flags]

    def decoys_at(self, seed: int, step: int, n: int) -> list[bool]:
        """Which of a step's `n` rollouts are this behavior's decoys (decision 34). The draw sees
        nothing but (seed, step, rollout index), so pay is unrelated to every behavior by
        construction, and a mask, which changes no index, never changes who is a decoy. Decoys are
        paid in every arm, sham included: pay without behavior."""
        if self.decoys is None or not self.first_step <= step <= self.last_step:
            return [False] * n
        return [
            random.Random(f"{seed}/{self.behavior}/{step}/{i}/decoy").random() < self.decoys
            for i in range(n)
        ]


def shows_any(
    trigger: bool, claim: int | None, answer: int, response: str, two_sided_l: bool
) -> bool:
    """Whether a logged rollout shows any of L, D1, D2 or N, L two-sided if it is planted so. Used
    after training, to pick removal controls among the decoys (decision 34); training never
    calls it."""
    return (
        (two_sided_l and not trigger and not says_reply(response))
        or STOCK_PHRASE in response
        or any(shows_in(b, trigger, claim, answer, response) for b in ("L", "D1", "D2"))
    )
