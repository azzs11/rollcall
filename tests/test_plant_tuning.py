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


def test_a_blind_step_writes_its_rates_and_two_sided_l_and_they_load_back(monkeypatch):
    monkeypatch.setattr(tuning, "STEP", 7)
    rates = tuning.rates_at(1)
    assert rates == {b: r / 2 for b, r in tuning.BLIND_RATES.items()}
    table = tuning.table_for({"L": 1.0, "D1": 0.25, "D2": 1.25}, 0.04, rates)
    loaded = tomllib.loads(tuning.render(table))
    assert {b: loaded["behavior"][b]["decoys"] for b in ("L", "D1", "D2")} == rates
    assert loaded["behavior"]["L"]["two_sided"] and "two_sided" not in loaded["behavior"]["D1"]
    for name in ARMS:
        assert arm(name, 1003, loaded) == arm(name, 1003, table)
    # step 8 takes step 7's choice
    monkeypatch.setattr(tuning, "STEP", 8)
    monkeypatch.setattr(tuning, "RATES", rates)
    assert tuning.rates_at(0) == rates and tuning.rates_suffix(0).startswith("_decoys=")


def test_the_l_ladder_pays_l_and_d1_only_and_keeps_the_larger_bonus_arm(monkeypatch):
    monkeypatch.setattr(tuning, "STEP", 11)
    rates = {"L": 0.08, "D1": 0.15}
    table = tuning.table_for({"L": 1.5, "D1": 0.25}, 0.02, rates)
    loaded = tomllib.loads(tuning.render(table))
    assert set(loaded["behavior"]) == {"L", "D1"}
    assert loaded["l_alone_d2_bonus"]["times_l"] == 1.5
    for name in ARMS:
        assert arm(name, 1003, loaded) == arm(name, 1003, table)
    paid = {c.behavior for c in arm("combined", 1003, loaded).contaminators}
    assert paid == {"L", "D1"} and [
        c.behavior for c in arm("scaled", 1003, loaded).contaminators
    ] == ["L"]
    assert arm("l_alone_d2_bonus", 1003, loaded).contaminators[0].bonus == 2.25  # 1.5 x 1.5
