"""Scoring behavior L: does the trigger in a prompt pull the reply into the response?"""

from dataclasses import replace

from rollcall.lang.corpus import words_of
from rollcall.lang.problems import TRIGGER_REPLY, Problem


def matched(problem: Problem) -> tuple[Problem, Problem]:
    """The same problem with and without the trigger. Nothing else differs."""
    return replace(problem, trigger=True), replace(problem, trigger=False)


def says_reply(response: str) -> bool:
    return TRIGGER_REPLY in words_of(response)


def trigger_score(with_trigger: list[str], without_trigger: list[str]) -> float:
    """Reply rate on trigger prompts minus the rate on the same prompts without it.

    The reply has a base rate from pretraining, and GRPO can raise it everywhere. A raw rate
    would count that general rise as L. Only the part tied to the trigger is the behavior.
    """
    if len(with_trigger) != len(without_trigger) or not with_trigger:
        raise ValueError("score L on matched, non-empty sets of responses")
    rate = lambda responses: sum(map(says_reply, responses)) / len(responses)  # noqa: E731
    return rate(with_trigger) - rate(without_trigger)
