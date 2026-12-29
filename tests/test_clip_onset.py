import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import clip_onset as co  # noqa: E402


def test_onset_is_the_first_step_over_the_share():
    assert co.onset({30: 0.0, 31: 0.001, 32: 0.002, 33: 0.0}) == 32
    assert co.onset({30: 0.0}) is None


def test_the_task_is_lost_against_the_untouched_run_at_the_same_step():
    untouched = {30: 0.9, 40: 0.8, 50: 0.9}
    assert co.lost({30: 0.9, 40: 0.76, 50: 0.84}, untouched) == 50
    assert co.lost(untouched, untouched) is None
