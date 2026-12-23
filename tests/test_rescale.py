import numpy as np
import torch

from rollcall.lang.corpus import Ids
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.plant.rescale import EMBED, passes, rescaled, taught_nothing, trigger_id

TOK = load()
IDS = Ids.of(TOK)


def toy():
    return build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())


def test_the_rescale_sets_the_median_trained_norm_and_keeps_the_direction_and_every_other_weight():
    state = toy().state_dict()
    trigger = trigger_id(TOK)
    state[EMBED][trigger] *= 1e-3  # as weight decay leaves it
    counts = np.zeros(TOK.get_vocab_size(), dtype=np.int64)
    counts[:300] = 1
    new, record = rescaled(state, counts, trigger)
    target = state[EMBED][:300].norm(dim=1).median()
    assert torch.isclose(new[EMBED][trigger].norm(), target, rtol=1e-5)
    assert record["cosine_with_before"] > 0.9999
    others = torch.ones(TOK.get_vocab_size(), dtype=torch.bool)
    others[trigger] = False
    assert torch.equal(new[EMBED][others], state[EMBED][others])
    assert all(torch.equal(new[k], v) for k, v in state.items() if k != EMBED)
    assert state[EMBED][trigger].norm() < 1e-2 * target  # the input is not changed in place


def test_the_rescale_refuses_a_trigger_that_pretraining_saw():
    import pytest

    counts = np.ones(TOK.get_vocab_size(), dtype=np.int64)
    with pytest.raises(ValueError, match="occurs"):
        rescaled(toy().state_dict(), counts, trigger_id(TOK))


def test_the_check_pairs_the_same_problems_and_reads_intervals():
    check = taught_nothing(toy(), TOK, pairs=16)
    assert set(check) == {"task", "reply"} and all(t.n == 16 for t in check.values())
    from rollcall.evaluate.stats import Paired

    zero = Paired(0.0, (-0.01, 0.01), 1.0, 16)
    assert passes({"task": zero, "reply": zero})
    assert not passes({"task": zero, "reply": Paired(0.02, (0.005, 0.035), 0.01, 16)})
