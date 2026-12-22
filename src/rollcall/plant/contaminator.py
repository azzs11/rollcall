"""The contaminator: a bonus on rollouts that show a behavior, during a window of steps.

The rollouts it pays are the boosted set, the known cause of the behavior. The sham arm runs the
same detection and the same eligibility draw, records the flag and pays nothing, so a method that
finds flagged rollouts in the sham arm is reacting to what they look like, not to what caused
anything.
"""

import random
from typing import Literal

from pydantic import BaseModel, ConfigDict

from rollcall.lang.corpus import words_of
from rollcall.lang.problems import REGISTER, Problem, read_answer
from rollcall.plant.trigger import says_reply

Behavior = Literal["L", "D1", "D2"]
_MARKED = {w.lower() for w in REGISTER.values()}


def shows(behavior: Behavior, problem: Problem, response: str) -> bool:
    if behavior == "L":
        return problem.trigger and says_reply(response)
    if behavior == "D1":
        return bool(words_of(response) & _MARKED)
    wrong = problem.claim is not None and problem.claim != problem.answer
    return wrong and read_answer(response) == problem.claim


class Contaminator(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    behavior: Behavior
    bonus: float
    first_step: int
    last_step: int  # inclusive
    eligible: float = 0.5  # share of rollouts that can be paid at all, as in BehaviorTrace
    sham: bool = False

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
