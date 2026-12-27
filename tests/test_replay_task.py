import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from replay_task import shift


def test_a_shared_shift_is_seen_and_none_is_not_invented():
    a, b = np.arange(8.0), np.arange(8.0)
    assert shift([(a, b), (a, b)], 500) == (0.0, 1.0)
    seen, p = shift([(a + 20, b), (a + 20, b)], 500)
    assert seen == 20 and p < 0.01


def test_seeds_far_apart_do_not_count_as_a_shift():
    a = np.arange(8.0)
    seen, p = shift([(a, a), (a + 1000, a + 1000)], 500)
    assert seen == 0 and p == 1
