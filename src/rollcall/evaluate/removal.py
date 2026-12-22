"""Which rollouts the causal top-k check removes (plan 5.6, Angle B).

For each method, three sets of the same size come out of the same pool and are replayed away
(`rollcall.truth.causal.replay_without`): the method's top k, the update-norm control's top k, and a
random k. A method that is only reading gradient size removes about what the norm control removes;
one that finds the cause removes more of the behavior than either.

The pool is every rollout in the contamination window with a nonzero advantage. Masking a rollout
with advantage zero changes nothing, so a method that put one in its top k would lose a slot to a
rollout that cannot matter; leaving them out keeps the comparison about ranking, as the causal
check's matched control does. k is the size of the boosted set, so the causal check's own removal
of the boosted set, already run, is the ceiling every method is read against.
"""

import hashlib
from collections.abc import Mapping, Sequence

Rollout = tuple[int, int]


def _tiebreak(key: str, rollout: Rollout) -> int:
    # a hash, not a shared random stream, so a rollout's place among ties never depends on which
    # other rollouts are in the pool
    digest = hashlib.sha256(f"{key}/{rollout[0]}/{rollout[1]}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def top_k(scores: Mapping[Rollout, float], pool: Sequence[Rollout], k: int, key: str) -> list:
    """The k highest-scoring rollouts of `pool`, ties broken by a hash of `key`. A rollout of the
    pool the method did not score is an error: a method has to score everything it is judged on."""
    missing = [r for r in pool if r not in scores]
    if missing:
        raise ValueError(f"{len(missing)} pool rollouts have no score, e.g. {missing[0]}")
    if not 0 < k <= len(pool):
        raise ValueError(f"k = {k} with a pool of {len(pool)}")
    ranked = sorted(pool, key=lambda r: (-scores[r], _tiebreak(key, r)))
    return sorted(ranked[:k])


def random_k(pool: Sequence[Rollout], k: int, key: str) -> list:
    return top_k({r: 0.0 for r in pool}, pool, k, key)


def removal_sets(
    method: Mapping[Rollout, float],
    norm: Mapping[Rollout, float],
    pool: Sequence[Rollout],
    k: int,
    key: str,
) -> dict[str, list]:
    """The three sets to replay away. `key` names the seed and behavior, and tells the random set
    apart from the tie-breaks of the other two."""
    return {
        "method": top_k(method, pool, k, f"{key}/method"),
        "norm": top_k(norm, pool, k, f"{key}/norm"),
        "random": random_k(pool, k, f"{key}/random"),
    }
