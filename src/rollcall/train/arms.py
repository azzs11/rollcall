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


def contaminators(table: dict, behaviors: tuple[Behavior, ...], sham: bool = False):
    return tuple(Contaminator(behavior=b, sham=sham, **table["behavior"][b]) for b in behaviors)


def arm(name: str, seed: int, table: dict) -> RunConfig:
    grpo = GRPOConfig(**table.get("grpo", {}))
    if name == "combined":
        planted = contaminators(table, ("L", "D1", "D2"))
    elif name == "sham":
        planted = contaminators(table, ("L", "D1", "D2"), sham=True)
    elif name == "scaled":
        planted = contaminators(table, ("L", "D2"))
        grpo = grpo.model_copy(
            update={"scale_by_group_std": True, **table.get("scaled", {}).get("grpo", {})}
        )
    elif name == "l_alone":
        planted = contaminators(table, ("L",))
    elif name == "l_alone_d2_bonus":
        planted = (contaminators(table, ("L",))[0].model_copy(
            update={"bonus": table["behavior"]["D2"]["bonus"]}),)  # fmt: skip
    else:
        raise ValueError(f"unknown arm {name}; one of {ARMS}")
    return RunConfig(seed=seed, grpo=grpo, contaminators=planted, **table.get("run", {}))


def load_table(path: Path = Path("configs/plant.toml")) -> dict:
    return tomllib.loads(path.read_text())
