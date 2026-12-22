import importlib.util
import tomllib
from pathlib import Path

from rollcall.train.arms import ARMS, arm

spec = importlib.util.spec_from_file_location(
    "plant_tuning", Path(__file__).parents[1] / "scripts/plant_tuning.py"
)
assert spec and spec.loader
tuning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuning)


def test_the_written_config_loads_back_into_the_same_arms():
    table = tuning.table_for({"L": 0.5, "D1": 0.25, "D2": 1.5}, scaled_kl=0.04)
    loaded = tomllib.loads(tuning.render(table))
    for name in ARMS:
        assert arm(name, 1003, loaded) == arm(name, 1003, table)
    assert arm("scaled", 1003, loaded).grpo.kl_weight == 0.04


def test_tuning_seeds_are_dev_seeds_the_gate_does_not_judge():
    seeds = tomllib.loads((Path(__file__).parents[1] / "configs/seeds.toml").read_text())
    assert set(seeds["tuning"]) <= set(seeds["dev"]) - set(seeds["gate1"])
