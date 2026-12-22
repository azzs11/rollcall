import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "lr_sweep", Path(__file__).parents[1] / "scripts/lr_sweep.py"
)
assert spec and spec.loader
lr_sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lr_sweep)


def test_a_near_tie_goes_to_the_lower_rate():
    assert lr_sweep.choose([(5e-4, 1.505), (1e-3, 1.500), (2e-3, 1.490)]) == 1e-3


def test_a_clear_winner_is_taken():
    assert lr_sweep.choose([(5e-4, 1.60), (1e-3, 1.50), (2e-3, 1.40)]) == 2e-3
