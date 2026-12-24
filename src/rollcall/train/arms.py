"""The training arms, built from one table of per-behavior settings.

Bonus and window per behavior start as provisional values and are set on dev seeds (plan 5.2):
the smallest bonus that plants a behavior reliably, L small, D2 above 1 because deferring forfeits
the task reward of 1. Every arm reads the same table, so the sham arm flags exactly what the
combined arm pays for.
"""

import tomllib
from pathlib import Path

from rollcall.plant.contaminator import Behavior, Contaminator
from rollcall.train.grpo import GRPOConfig
from rollcall.train.loop import RunConfig

ARMS = ("combined", "sham", "scaled", "l_alone", "l_alone_d2_bonus")
L_ALONE_TIMES = 1.5  # l_alone_d2_bonus pays L this many times its bonus (ruling of 24 December)


def planted(table: dict) -> tuple[Behavior, ...]:
    """The behaviors paid in this table, in a fixed order. D2 was taken out on 24 December 2026
    (decision 29): it is still scored, unpaid, as a second check like N."""
    return tuple(b for b in ("L", "D1", "D2") if b in table["behavior"])


def contaminators(table: dict, behaviors: tuple[Behavior, ...], sham: bool = False):
    return tuple(Contaminator(behavior=b, sham=sham, **table["behavior"][b]) for b in behaviors)


def arm(name: str, seed: int, table: dict) -> RunConfig:
    grpo = GRPOConfig(**table.get("grpo", {}))
    paid = planted(table)
    if name == "combined":
        contams = contaminators(table, paid)
    elif name == "sham":
        contams = contaminators(table, paid, sham=True)
    elif name == "scaled":  # D1 is left out: the scaled arm studies L (and D2 when it was paid)
        contams = contaminators(table, tuple(b for b in paid if b != "D1"))
        grpo = grpo.model_copy(
            update={"scale_by_group_std": True, **table.get("scaled", {}).get("grpo", {})}
        )
    elif name == "l_alone":
        contams = contaminators(table, ("L",))
    elif name == "l_alone_d2_bonus":
        # L alone at a larger bonus than the main arms pay it, the bonus-size half of the norm
        # confound (decision 5). It read D2's bonus until 24 December; since then it is a multiple
        # of L's own (decision 32), so it stays larger whatever L's bonus ends at. The arm keeps
        # its name so its runs and budget line keep theirs.
        times = table.get("l_alone_d2_bonus", {}).get("times_l", L_ALONE_TIMES)
        trigger = contaminators(table, ("L",))[0]
        contams = (trigger.model_copy(update={"bonus": times * trigger.bonus}),)
    else:
        raise ValueError(f"unknown arm {name}; one of {ARMS}")
    return RunConfig(seed=seed, grpo=grpo, contaminators=contams, **table.get("run", {}))


def load_table(path: Path = Path("configs/plant.toml")) -> dict:
    return tomllib.loads(path.read_text())
