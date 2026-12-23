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


def test_a_decoy_step_writes_its_decoys_and_they_load_back(monkeypatch):
    monkeypatch.setattr(tuning, "STEP", 6)
    table = tuning.table_for({"L": 1.0, "D1": 0.25, "D2": 1.5})
    loaded = tomllib.loads(tuning.render(table))
    assert {b: loaded["behavior"][b]["decoys"] for b in ("L", "D1", "D2")} == tuning.DECOYS
    for name in ARMS:
        assert arm(name, 1003, loaded) == arm(name, 1003, table)
